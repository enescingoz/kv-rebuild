"""Audit a sealed prefix while later segments are still being built."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from cone import Tape
from dense_reference import CONTEXT, digest
from history_readback import data, prefix
from history_readback import run as readback
from native import LAYERS
from packed_archive import FORMAT, segment_path

CONTROLS = Path(__file__).resolve().parents[1] / "runs" / "overnight"


def sealed(journal, n):
    """Ignore all in-flight layers and take exactly one generation of the journal."""
    count, remainder = divmod(n, CONTEXT)
    parts, reports = journal["segments"][:count], journal["reports"][:count]
    if (
        n <= 0
        or remainder
        or len(parts) != count
        or len(reports) != count
        or journal["segment"] != CONTEXT
        or journal["format"] != FORMAT
        or n > journal["identity"]["tokens"]
    ):
        raise ValueError("Requested prefix is not sealed")
    for i, (part, record) in enumerate(zip(parts, reports, strict=True)):
        if (
            part["start"] != i * CONTEXT
            or part["rows"] != CONTEXT
            or record["end"] != (i + 1) * CONTEXT
            or len(part["layers"]) != LAYERS
            or len(record["layers"]) != LAYERS
            or any(set(files) != {"0k", "0v", "1k", "1v"} for files in part["layers"])
        ):
            raise ValueError("Invalid sealed segment")
    return parts, reports


def run(root, through, controls):
    root = root.resolve()
    journal = data(root / "progress.json")
    parts, reports = sealed(journal, through)
    tape_path = root / "history.qbc"
    full = journal["identity"]
    tape = Tape(tape_path.read_bytes())
    if tape.size != full["tokens"] or digest(tape_path) != full["tape_sha256"]:
        raise ValueError("Different token archive")
    info = prefix(full, tape.read(0, through), through)
    stock = controls / "native-reference.json"
    base = controls / "million-build.json"
    extra = controls / "million-extension.json"
    stop = data(extra)["extended_tokens"]
    if through < stop or stop % CONTEXT:
        raise ValueError("Need the complete independent extension")
    # Give the existing checker an immutable view without publishing a new live
    # manifest. The links in this private directory only point at sealed files.
    with TemporaryDirectory(prefix="kv-verify-") as scratch:
        view = Path(scratch)
        (view / "history.qbc").symlink_to(tape_path)
        size = 0
        for part in parts:
            for i, files in enumerate(part["layers"]):
                for slot, meta in files.items():
                    path = segment_path(root, part["start"], i, int(slot[0]), slot[1])
                    (view / path.name).symlink_to(path)
                    size += meta["bytes"]
        manifest = view / "packed.json"
        manifest.write_text(
            json.dumps(
                {"format": FORMAT, "identity": info, "segments": parts}, sort_keys=True
            )
        )
        build = view / "build.json"
        # Omit timing values so later checkpoints of the same bytes have the
        # same view fingerprint.
        segments = [
            {
                "end": r["end"],
                "last": r["last"],
                "layers": [{"kv_sha256": x["kv_sha256"]} for x in r["layers"]],
            }
            for r in reports
        ]
        build.write_text(
            json.dumps(
                {
                    "identity": info,
                    "tokens_verified": through,
                    "target_tokens": tape.size,
                    "segment": CONTEXT,
                    "reference_sha256": journal["reference_sha256"],
                    "native_checked": data(stock)["identity"]["tokens"],
                    "manifest_sha256": digest(manifest),
                    "packed_bytes": size,
                    "segments": segments,
                },
                sort_keys=True,
            )
        )
        result = readback(
            SimpleNamespace(
                directory=view,
                build=build,
                native=stock,
                staged=base,
                first=controls / "aligned-full.json",
                base=base,
                extension=extra,
            )
        )
    result["sealed_reader_sha256"] = digest(Path(__file__))
    result["appended_tensor_digests"] = 2 * LAYERS
    result["extension_end"] = reports[stop // CONTEXT - 1]["last"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--through", type=int, required=True)
    p.add_argument("--controls", type=Path, default=CONTROLS)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Use a fresh output file")
    result = run(a.directory, a.through, a.controls)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
