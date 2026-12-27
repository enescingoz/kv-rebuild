"""Measure speculative tree decoding. Only consult saved outputs after generation."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from branch_verify import BranchReader
from cone import Tape
from decode_reference import RUNS, STEPS, TOKENS, open_checked
from dense_archive import DenseArchive
from dense_reference import digest
from dense_session import describe
from experiment import encode
from footprint import peak_bytes
from kv_benchmark import SPEED
from native import DEFAULT_MODEL, LAYERS
from resident_kv import load_qwen
from staged_dense import decoder, head


def validate(result, baseline):
    n = result["tokens"]
    if len(result["scores"]) != STEPS or result["identity"]["tokens"] != n:
        raise ValueError("Incomplete continuation or wrong context length")
    if result["manifest_sha256"] != baseline["manifest_sha256"]:
        raise ValueError("Wrong cache")
    if n == TOKENS:
        if (
            result["identity"] != baseline["identity"]
            or result["prompt_sha256"] != baseline["prompt_sha256"]
            or result["scores"] != baseline["scores"]
        ):
            raise ValueError("2M reference mismatch")
    else:
        if result["identity"]["input_sha256"] != baseline["input_sha256"]:
            raise ValueError("Wrong input")
        length = len(result["scores"])
        if [s["token"] for s in result["scores"]] != baseline["ids"][:length] or [
            s["logits_sha256"] for s in result["scores"]
        ] != baseline["logits"][:length]:
            raise ValueError("Stock reference mismatch")


def run(args, pool):
    root = args.directory
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    if args.packed:
        ids, archive, meta = open_checked(root, pool)
        reference = RUNS / f"dynamic/reference-{TOKENS}.json"
    else:
        tape = Tape((root / "input.qbc").read_bytes())
        info = describe(DEFAULT_MODEL, tape)
        archive = DenseArchive(root, info)
        if archive.size not in (65536, 130560):
            raise ValueError("Use one of the stock fixtures")
        reference = RUNS / f"reader/parity-stock-{archive.size}.json"
        ids = encode(Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json")), SPEED)
        meta = {
            "identity": info,
            "manifest_sha256": digest(root / "manifest.json"),
            "prompt_sha256": sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest(),
            "prompt_tokens": len(ids),
        }
    if args.layers == LAYERS:
        model, _ = load_qwen(DEFAULT_MODEL)
        layers = model.layers
    else:
        model = head(DEFAULT_MODEL)
        layers = [decoder(DEFAULT_MODEL, i) for i in range(args.layers)]
    reader_type = BranchReader
    if getattr(args, "grouped", False):
        from grouped_verify import GroupedReader

        reader_type = GroupedReader
    reader = reader_type(archive, model, layers=layers)
    ready = perf_counter()
    print("open", archive.size, round(ready - start, 2), peak_bytes(), flush=True)

    def progress(batch):
        print(
            "release",
            len(batch),
            round(perf_counter() - ready, 2),
            peak_bytes(),
            flush=True,
        )

    result = reader.generate(
        ids, STEPS, args.depth, args.width, args.rows, on_tokens=progress
    )
    result.update(
        meta,
        tokens=archive.size,
        depth=args.depth,
        width=args.width,
        rows=args.rows,
        resident_layers=args.layers,
        setup_s=ready - start,
        peak_bytes=peak_bytes(),
    )
    if reader_type is not BranchReader:
        result["method"] = "grouped_metal"
    validate(result, json.loads(reference.read_bytes()))
    result["reference_sha256"] = digest(reference)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--width", type=int, default=2)
    p.add_argument("--rows", type=int, default=4096)
    p.add_argument("--layers", type=int, default=LAYERS, choices=range(LAYERS + 1))
    p.add_argument("--packed", action="store_true")
    p.add_argument(
        "--grouped", action="store_true", help="Use the M5 single-token Metal kernels"
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a fresh output path")
    with ThreadPoolExecutor(4) as pool:
        result = run(args, pool)
    print(
        "matched",
        len(result["scores"]),
        "scans",
        len(result["rounds"]),
        "tps",
        result["decode_tps"],
        "peak",
        result["peak_bytes"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
