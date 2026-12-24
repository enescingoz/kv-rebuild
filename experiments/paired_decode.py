"""Rotate the three readers through identical queries in one process."""

import argparse
import gc
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx

from dense_reference import BLOCK, CONTEXT, QUESTIONS, digest
from experiment import encode
from native import DEFAULT_MODEL
from packed_probe import open_archive, predict


def schedule():
    """Each mode goes first, second and last twice. Reverse both orders on pass two."""
    methods = ("direct", "keys", "pair")
    if len(QUESTIONS) != 3:
        raise ValueError("Expected three prompts")
    for trial in (0, 1):
        for q in range(3) if not trial else range(2, -1, -1):
            modes = methods[q:] + methods[:q]
            for mode in modes if not trial else reversed(modes):
                yield trial, q, mode


def run(args, pool):
    report, tokens, tok, info, archive, resident, opened = open_archive(args, pool)
    n = archive.size
    reference = json.loads(args.reference.read_bytes())
    if (
        reference["identity"] != info
        or not reference["after_all_tokens"]
        or reference["build_sha256"] != digest(args.build)
        or len(reference["branches"]) != 3
        or n <= BLOCK
        or n > 16 * CONTEXT
    ):
        raise ValueError("Expected a complete matching reference of at most 2M tokens")
    suffix = predict(
        args.model, archive, n - BLOCK, tokens[-BLOCK:].tolist(), 1, False, resident
    )
    if suffix["scores"] != [report["segments"][-1]["last"]]:
        raise ValueError("Final block mismatch")
    rows = []
    for trial, q, mode in schedule():
        ids = encode(tok, QUESTIONS[q])
        if n + len(ids) + 3 > CONTEXT and not args.extrapolate:
            raise ValueError("Explicit extrapolation required")
        goal = reference["branches"][q]
        if (
            goal["question"],
            goal["prefix"],
            goal["input_tokens"],
            len(goal["scores"]),
        ) != (q, n, len(ids), 4):
            raise ValueError("Unexpected prompt or length")
        gc.collect()
        mx.clear_cache()
        row = predict(
            args.model,
            archive,
            n,
            ids,
            4,
            False,
            resident,
            prefetch=None if mode == "direct" else mode,
        )
        if (
            row["scores"] != goal["scores"]
            or row["packed_bytes_read"] != 4 * report["packed_bytes"]
        ):
            raise ValueError("Different scores or file traffic")
        print(
            trial,
            q,
            mode,
            round(row["first_s"], 3),
            round(row["seconds"], 3),
            flush=True,
        )
        rows.append(dict(row, trial=trial, question=q, mode=mode))
    return {
        "identity": info,
        "build_sha256": digest(args.build),
        "reference_sha256": digest(args.reference),
        "uncached_workers": 4,
        "after_all_tokens": True,
        "extrapolated": bool(args.extrapolate),
        "resident": args.resident,
        "open_s": opened,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for name in ("directory", "build", "reference", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--extrapolate", action="store_true")
    p.add_argument("--resident", action="store_true")
    p.set_defaults(mapped=False, uncached=True, prefetch="pair")
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Choose a fresh result path")
    with ThreadPoolExecutor(4) as workers:
        result = run(args, workers)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
