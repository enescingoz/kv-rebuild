"""Matched short-stream controls and capacity stress. Does not require external data."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import numpy as np

from experiment import blocks, encode, probes, run
from native import CHUNK, DEFAULT_MODEL, load_model


def code_blocks(tok, length, seed, records):
    """Non-templated control. Only the project's own Python source is used.

    Keep labels, offsets, prompts and scoring identical to the synthetic
    control. The inserted text overwrites part of the code, which is never
    executed. The benchmark is about copying codes, not about writing code.
    """
    root = Path(__file__).resolve().parent
    names = (
        "native.py",
        "experiment.py",
        "query.py",
        "test_native.py",
        "audit.py",
        "controls.py",
    )
    raw = "\n".join((root / name).read_text(encoding="utf-8") for name in names)
    tokens = encode(tok, raw)
    if length > len(tokens):
        raise ValueError(
            f"Only {len(tokens)} source tokens available. Choose a shorter stream."
        )
    tokens = tokens[:length]
    prev = 0
    for rec in records:
        ids = encode(tok, rec.sentence())
        stop = rec.position + len(ids)
        if rec.position < prev or stop > length:
            raise ValueError("Invalid or overlapping record")
        tokens[rec.position : stop] = ids
        prev = stop
    for i in range(0, length, CHUNK):
        yield tokens[i : i + CHUNK]


def growing(model, tok, args, source=blocks):
    """Stock attention and a growing full cache on a feasible prefix."""
    from mlx_lm.models.cache import KVCache

    cache = [KVCache() for _ in model.layers]
    records = probes(args.tokens, args.seed, args.probes)
    fingerprint = sha256()
    start = time.monotonic()
    for block in source(tok, args.tokens, args.seed, records):
        fingerprint.update(np.asarray(block, dtype="<u4").tobytes())
        h = model(mx.array([block]), cache=cache)
        if not mx.all(mx.isfinite(h)).item():
            raise FloatingPointError("Nonfinite output")
    seconds = time.monotonic() - start
    if any(layer.offset != args.tokens for layer in cache):
        raise RuntimeError("Full KV size mismatch")
    size = sum(layer.keys.nbytes + layer.values.nbytes for layer in cache)

    def answer(prompt):
        ids = encode(tok, prompt)
        out = []
        for _ in range(6):
            h = model(mx.array([ids]), cache=cache)
            ids = [mx.argmax(model.embed_tokens.as_linear(h[0, -1])).item()]
            out.extend(ids)
        for layer in cache:
            layer.trim(layer.offset - args.tokens)
        return tok.decode(out)

    rows = []
    for r in records:
        reply = answer(r.prompt())
        completion = answer(r.prefix())
        rows.append(
            {
                "label": r.label,
                "offset": r.position,
                "expected": r.value,
                "actual": reply,
                "completion": completion,
                "completion_correct": completion == r.value,
                "correct": reply == r.value,
            }
        )
    print(
        json.dumps(
            {
                "background": source.__name__,
                "input_sha256": fingerprint.hexdigest(),
                "policy": "full",
                "seed": args.seed,
                "tokens": args.tokens,
                "probes": args.probes,
                "prefill_kv_bytes": size,
                "ingest_seconds": round(seconds, 3),
                "asked": len(rows),
                "correct": sum(x["correct"] for x in rows),
                "completion_correct": sum(x["completion_correct"] for x in rows),
                "answers": rows,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=10719)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Include a stock cache comparison at this length",
    )
    parser.add_argument(
        "--code",
        action="store_true",
        help="Replace the synthetic background with this repository’s Python source",
    )
    args = parser.parse_args()
    source = code_blocks if args.code else blocks
    if args.tokens < 4096 or args.tokens % 128:
        parser.error("Use a multiple of 128, at least 4096")
    mx.set_cache_limit(64 << 20)
    model, tokenizer = load_model(args.model)
    if args.full:
        if args.tokens > model.args.max_position_embeddings:
            parser.error(
                "Full comparison requires a length within the checkpoint context"
            )
        args.probes = 5
        growing(model, tokenizer, args, source)
    args.save = None
    # At fixed length and probe count every policy sees the same inputs.
    for args.probes, args.policy in [(5, "recent"), (5, "rare"), (16, "rare")]:
        mx.reset_peak_memory()
        run(model, tokenizer, args, source)
