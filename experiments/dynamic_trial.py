"""Benchmark dynamic KV against saved independent full-attention predictions."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx

from cone import Tape
from dense_archive import DenseArchive
from dense_reference import QUESTIONS, digest
from dense_session import describe
from dynamic_kv import DynamicReader
from experiment import encode
from footprint import peak_bytes
from kv_benchmark import SPEED
from native import DEFAULT_MODEL
from packed_probe import open_archive
from resident_kv import load_qwen
from staged_dense import decoder, head

RUNS = Path(__file__).resolve().parents[1] / "runs"


def run(args, pool):
    mx.set_cache_limit(16 << 20)
    t = perf_counter()
    root = args.directory
    if args.packed:
        build = RUNS / "research/seg-2097152.json"
        opts = SimpleNamespace(
            directory=root,
            build=build,
            model=DEFAULT_MODEL,
            extrapolate=True,
            resident=False,
            prefetch=False,
            mapped=False,
            uncached=False,
        )
        report, _, tok, info, archive, _, _ = open_archive(opts, pool)
        manifest = report["manifest_sha256"]
        prompts = QUESTIONS
        ref = RUNS / "research/audit-2097152.json"
        steps = 4
    else:
        tape = Tape((root / "input.qbc").read_bytes())
        info = describe(DEFAULT_MODEL, tape)
        archive = DenseArchive(root, info)
        manifest = digest(root / "manifest.json")
        prompts = [SPEED]
        ref = RUNS / f"reader/parity-stock-{archive.size}.json"
        steps = args.steps
    if args.resident_layers == 28:
        model, tok = load_qwen(DEFAULT_MODEL)
        reader = DynamicReader(archive, model, layers=model.layers)
    else:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
        layers = [decoder(DEFAULT_MODEL, i) for i in range(args.resident_layers)]
        reader = DynamicReader(archive, head(DEFAULT_MODEL), layers=layers)
    setup = perf_counter() - t
    print("checked archive", archive.size, setup, peak_bytes(), flush=True)
    branches = []
    for prompt in prompts:
        ids = encode(tok, prompt)
        row = reader.generate(ids, steps, args.draft, args.pages)
        row["input_tokens"] = len(ids)
        branches.append(row)
        print(
            "generated",
            len(row["scores"]),
            "scans",
            len(row["rounds"]),
            "peak",
            peak_bytes(),
            "tok/s",
            row["decode_tps"],
            flush=True,
        )
    # Reference scores are only opened after all model calls.
    reference = json.loads(ref.read_bytes())
    if args.packed:
        if (
            not reference["passed"]
            or reference["identity"] != info
            or reference["build_sha256"] != digest(build)
        ):
            raise ValueError("Wrong reference")
        for row, expected in zip(branches, reference["branches"], strict=True):
            if (
                row["scores"] != expected["scores"]
                or row["input_tokens"] != expected["input_tokens"]
            ):
                raise ValueError("Prediction, hidden state or logits mismatch")
    else:
        if (
            manifest != reference["manifest_sha256"]
            or info["input_sha256"] != reference["input_sha256"]
        ):
            raise ValueError("Wrong reference")
        scores = branches[0]["scores"]
        if [s["token"] for s in scores] != reference["ids"][:steps] or [
            s["logits_sha256"] for s in scores
        ] != reference["logits"][:steps]:
            raise ValueError("Prediction or logits mismatch")
    return {
        "tokens": archive.size,
        "resident_layers": args.resident_layers,
        "manifest_sha256": manifest,
        "input_sha256": info["input_sha256"],
        "tape_bytes": info["tape_bytes"],
        "kv_bytes": getattr(archive, "packed_bytes", info["kv_bytes"]),
        "draft": args.draft,
        "pages": args.pages,
        "setup_s": setup,
        "branches": branches,
        "peak_bytes": peak_bytes(),
        "reference_sha256": digest(ref),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--resident-layers", type=int, choices=range(29), default=28)
    p.add_argument("--draft", type=int, default=3)
    p.add_argument("--pages", type=int, default=32)
    p.add_argument(
        "--packed",
        action="store_true",
        help="2M extrapolation with three four-step reference branches",
    )
    args = p.parse_args()
    if not 2 <= args.steps <= 256:
        p.error("Choose 2 to 256 steps")
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = run(args, pool)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
