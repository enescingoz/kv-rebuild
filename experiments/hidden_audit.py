"""Compare final BF16 rows and block predictions to an independent audit checkpoint."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx

from dense_reference import BLOCK, digest, measure
from full_reference import settings
from native import DEFAULT_MODEL, LAYERS
from staged_dense import HIDDEN, head
from streamed_reference import read_rows

ROW_BYTES = 2 * HIDDEN


def check_rows(source, start, stop, expected):
    """Hash exactly one segment. Offsets are relative to the unanchored suffix."""
    if not 0 <= start < stop or start % BLOCK or stop % BLOCK:
        raise ValueError("Invalid hidden range")
    source.seek(start * ROW_BYTES)
    h = sha256()
    for _ in range(start, stop, BLOCK):
        data = source.read(BLOCK * ROW_BYTES)
        if len(data) != BLOCK * ROW_BYTES:
            raise ValueError("Truncated hidden segment")
        h.update(data)
    if h.hexdigest() != expected:
        raise ValueError("Final hidden segment mismatch")


def plan(build, native, anchor, require_all):
    n = build["tokens_verified"]
    if (
        not 0 <= anchor < n
        or native["method"] != "stock_mlx_lm"
        or not 0 < build["native_checked"] <= n
        or native["identity"]["tokens"] != build["native_checked"]
        or anchor % BLOCK
        or len(native["blocks"]) * BLOCK != build["native_checked"]
    ):
        raise ValueError("Wrong anchor or native coverage")
    blocks = {
        i * BLOCK: b for i, b in enumerate(native["blocks"], 1) if i * BLOCK > anchor
    }
    rows = []
    start = 0
    for segment in build["segments"]:
        end = segment["end"]
        if not start < end <= n or end % BLOCK or len(segment["layers"]) != LAYERS:
            raise ValueError("Invalid segment boundaries")
        if end > anchor:
            if end in blocks and blocks[end] != segment["last"]:
                raise ValueError("Native and packed boundary differ")
            blocks[end] = segment["last"]
            final = segment["layers"][-1]
            if "hidden_sha256" in final and start >= anchor:
                rows.append((start, end, final["hidden_sha256"]))
        start = end
    if start != n or (require_all and sum(b - a for a, b, _ in rows) != n - anchor):
        raise ValueError("Incomplete final hidden coverage")
    return rows, blocks


def run(a):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("Use the original Metal backend")
    mx.set_cache_limit(8 << 20)
    build, ref, native = [
        json.loads(p.read_bytes()) for p in (a.build, a.reference, a.native)
    ]
    info = build["identity"]
    n = build["tokens_verified"]
    offset = ref["anchor_tokens"]
    root = a.checkpoint
    meta = json.loads((root / "audit.json").read_bytes())
    inputs = meta["inputs"]
    if (
        ref["method"] != "stock_layer_audit"
        or not ref["passed"]
        or ref["independently_computed_rows"] != n - offset
        or bool(offset) != bool(ref["anchor_sha256"])
        or info["tokens"] != n
        or ref["identity"] != info
        or inputs["identity"] != info
        or ref["context"] != settings(a.model)
        or info["mlx"] != mx.__version__
        or info["mlx_lm"] != version("mlx-lm")
        or digest(a.model / "model.safetensors") != info["weights_sha256"]
        or digest(a.model / "config.json") != info["config_sha256"]
        or ref["build_sha256"] != digest(a.build)
        or inputs["build"] != ref["build_sha256"]
        or inputs["anchor"] != ref["anchor_sha256"]
        or inputs["probe"] != ref["probe_sha256"]
        or digest(a.native) != build["reference_sha256"]
        or meta["hashes"] != ref["layer_sha256"]
        or meta["hashes"] != [s["kv_sha256"] for s in build["segments"][-1]["layers"]]
    ):
        raise ValueError("Mismatched checkpoint, model, or reference")
    if ref.get("row_storage") == "disk":
        if (
            inputs["implementation"] != ref["implementation"]
            or inputs["direct"] != ref["direct_buffer"]
            or meta["sha256"] != ref["hidden_file_sha256"]
        ):
            raise ValueError("Wrong streamed checkpoint")
    elif inputs["implementation"] != digest(
        Path(__file__).with_name("full_reference.py")
    ):
        raise ValueError("Wrong reference implementation")
    source = root / f"hidden-{LAYERS}.bf16"
    extra = sum(b["input_tokens"] + len(b["scores"]) - 1 for b in ref["branches"])
    if (
        source.stat().st_size != (n - offset + extra) * ROW_BYTES
        or digest(source) != meta["sha256"]
    ):
        raise ValueError("Incomplete or corrupt reference rows")
    rows, blocks = plan(build, native, offset, a.require_all)
    output = head(a.model)
    with source.open("rb") as f:
        for start, end, h in rows:
            check_rows(f, start - offset, end - offset, h)
        for end, expected in blocks.items():
            f.seek((end - offset - BLOCK) * ROW_BYTES)
            actual = measure(output, output.norm(read_rows(f, BLOCK)))
            if actual != expected:
                raise ValueError(f"Normalized hidden or vocabulary mismatch at {end}")
    return {
        "sha256": {
            "build": digest(a.build),
            "reference": digest(a.reference),
            "native": digest(a.native),
            "checkpoint": meta["sha256"],
            "script": digest(Path(__file__)),
        },
        "tokens": n,
        "anchor": offset,
        "branch_rows_excluded": extra,
        "raw_final_ranges": [[s, e] for s, e, _ in rows],
        "raw_final_rows": sum(e - s for s, e, _ in rows),
        "normalized_block_ends": sorted(blocks),
        "normalized_values": sum(r["hidden_elements"] for r in blocks.values()),
        "logits": sum(r["logits_elements"] for r in blocks.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("build", "reference", "native", "checkpoint", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="Fail on missing raw final hidden rows in the recomputed suffix.",
    )
    args = parser.parse_args()
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(
        report["raw_final_rows"],
        "raw rows,",
        len(report["normalized_block_ends"]),
        "normalized blocks,",
        report["logits"],
        "logits",
    )
