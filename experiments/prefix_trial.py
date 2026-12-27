"""Check short continuations on earlier verified prefixes without rebuilding KV."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from cone import Tape
from decode_reference import RUNS
from dense_reference import QUESTIONS, digest, identity
from experiment import encode
from footprint import peak_bytes
from grouped_verify import GroupedReader
from native import DEFAULT_MODEL
from packed_archive import FORMAT, PackedArchive, UncachedArchive
from resident_kv import load_qwen

SOURCES = {
    262144: "audit",
    524288: "wide",
    1048576: "wide",
    1572864: "audit",
    2097152: "audit",
}


def reference(n):
    return RUNS / f"research/{SOURCES[n]}-{n}.json"


def prefix_segments(manifest, build, info):
    """Reproduce the sealed manifest byte for byte using only complete segments."""
    n = info["tokens"]
    if (
        manifest["format"] != FORMAT
        or build["tokens_verified"] != n
        or build["identity"] != info
        or manifest["identity"]["tokens"] < n
    ):
        raise ValueError("Prefix is from another build")
    parts = [p for p in manifest["segments"] if p["start"] < n]
    if not parts or parts[-1]["start"] + parts[-1]["rows"] != n:
        raise ValueError("Expected a complete segment boundary")
    expected = {"format": FORMAT, "identity": info, "segments": parts}
    if (
        sha256(json.dumps(expected, indent=2).encode()).hexdigest()
        != build["manifest_sha256"]
    ):
        raise ValueError("The earlier sealed prefix has changed")
    return parts


class CheckedPrefix(UncachedArchive):
    """Keep the original large archive read-only. Validate every selected file."""

    def __init__(self, root, n, pool):
        self.pool = pool
        path = RUNS / f"research/seg-{n}.json"
        self.build_sha256 = digest(path)
        build = json.loads(path.read_bytes())
        tape = Tape((root / "history.qbc").read_bytes())
        if tape.size != build["target_tokens"] or n > tape.size:
            raise ValueError("Truncated history")
        ids = tape.read(0, n)
        self.identity = identity(DEFAULT_MODEL, Tape.build([ids]), ids)
        manifest = json.loads((root / "packed.json").read_bytes())
        parts = prefix_segments(manifest, build, self.identity)
        PackedArchive.__init__(self, root, self.identity, segments=parts)
        if self.packed_bytes != build["packed_bytes"]:
            raise ValueError("Unexpected packed prefix size")
        self.manifest_sha256 = build["manifest_sha256"]


def verify(report, control):
    if (
        report["identity"] != control["identity"]
        or report["build_sha256"] != control["build_sha256"]
        or len(report["probes"]) != len(QUESTIONS)
    ):
        raise ValueError("Invalid prefix or missing probes")
    for i, (r, h) in enumerate(zip(report["probes"], control["branches"], strict=True)):
        if (
            r["prompt"] != i
            or h["question"] != i
            or h["prefix"] != report["identity"]["tokens"]
            or len(r["scores"]) != 4
            or r["scores"] != h["scores"]
        ):
            raise ValueError(f"Mismatch on boundary prompt {i}")


def trial(root, n, pool):
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    archive = CheckedPrefix(root, n, pool)
    model, tok = load_qwen(DEFAULT_MODEL)
    reader = GroupedReader(archive, model, layers=model.layers)
    result = {
        "identity": archive.identity,
        "build_sha256": archive.build_sha256,
        "manifest_sha256": archive.manifest_sha256,
        "packed_bytes": archive.packed_bytes,
        "method": "grouped_metal",
        "depth": 2,
        "width": 7,
        "rows": 12288,
        "probes": [],
        "setup_s": perf_counter() - start,
    }
    print("open", n, round(result["setup_s"], 2), flush=True)
    for i, prompt in enumerate(QUESTIONS):
        row = reader.generate(
            encode(tok, prompt), 4, result["depth"], result["width"], result["rows"]
        )
        result["probes"].append(dict(row, prompt=i))
        print(
            "probe",
            i,
            len(row["rounds"]),
            round(row["total_s"], 2),
            peak_bytes(),
            flush=True,
        )
    result["peak_bytes"] = peak_bytes()
    # The frozen decoder outputs may be used only after generation.
    src = reference(n)
    verify(result, json.loads(src.read_bytes()))
    result["reference_sha256"] = digest(src)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("tokens", type=int, choices=sorted(SOURCES))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output file")
    with ThreadPoolExecutor(4) as pool:
        report = trial(args.directory, args.tokens, pool)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
