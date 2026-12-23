"""Post-compression lookup on a 4M-token Python stream with synthetic job records."""

import argparse
import json
import random
import time
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import numpy as np

from check_seek import SEED, N, source
from cone import Tape, window
from experiment import encode
from native import BYTES_PER_POSITION, DEFAULT_MODEL, SINK, generate, load_model
from pages import STEP, TAIL
from recall import COLORS


def questions(tok, seed, n):
    rng = random.Random(seed)
    count = n // 1024
    labels = rng.sample(range(100000, 1000000), count)
    codes = rng.sample(range(100000, 1000000), count)
    for i, label in enumerate(labels):
        key = f"job ZX{label}"
        kind = "color" if i % 2 else "access code"
        value = rng.choice(COLORS) if i % 2 else str(codes[i])
        start = i * 1024 + rng.randrange(48, 960)
        record = encode(tok, f"\n# The {kind} for {key} is {value}.\n")
        yield start, record, key, kind, value


def make_tape(tok, n):
    def edited():
        pos = 0
        changes = iter(questions(tok, SEED, n))
        patch = next(changes, None)
        skip = 0
        for buf in source(tok, "python", n):
            end = pos + len(buf)
            while patch is not None and patch[0] < end:
                start, record = patch[:2]
                if start > pos + skip:
                    yield buf[skip : start - pos]
                yield record
                skip = start + len(record) - pos
                patch = next(changes, None)
            if skip < len(buf):
                yield buf[skip:]
            skip = max(0, skip - len(buf))
            pos = end

    tape = Tape.build(edited())
    if tape.size != n:
        raise RuntimeError("Bad stream length")
    return tape


def ask(model, tok, tape, key, kind, *, build_window=window):
    # The only address supplied by the caller is the name in the question.
    # Search returns offsets, never a decoded answer.
    start = time.monotonic()
    matches = list(tape.find(encode(tok, " " + key)))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one occurrence of {key}, got {len(matches)}")
    at = matches[0]
    found = time.monotonic()
    cache = build_window(model, tape, at - 6, at + 19)
    ready = time.monotonic()
    query = (
        f"\nQuestion: What is the {kind} for {key}?\nAnswer: The {kind} for {key} is"
    )
    if kind == "access code":
        query += " "
    ids = encode(tok, query)
    count = 6
    reply = tok.decode(generate(model, cache, ids, count))
    return {
        "key": key,
        "kind": kind,
        "offset": at,
        "decoded": reply,
        "query_kv_bytes": (cache.size + len(ids) + count - 1) * BYTES_PER_POSITION,
        "search_seconds": round(found - start, 4),
        "seek_seconds": round(ready - found, 4),
        "total_seconds": round(time.monotonic() - start, 4),
    }


def grade(row, expected):
    actual = row["decoded"]
    if row["kind"] == "color":
        actual = actual.strip().split(".", 1)[0].split("\n", 1)[0]
    row.update(expected=expected, correct=actual == expected)


def run(model, tok, n, sample):
    tape = make_tape(tok, n)
    checksum = sha256(tape.data).hexdigest()
    # Questions are selected AFTER compression. This seed is a function of the
    # entire sealed tape. The grader can regenerate answers, the reader cannot.
    rng = random.Random(int(checksum, 16))
    indices = set(rng.sample(range(n // 1024), sample))
    results = []
    for i, (_, _, key, kind, expected) in enumerate(questions(tok, SEED, n)):
        if i not in indices:
            continue
        row = ask(model, tok, tape, key, kind)
        grade(row, expected)
        results.append(row)
        print(len(results), kind, key, row["correct"], flush=True)
    logical = max(
        (STEP + SINK + TAIL) * BYTES_PER_POSITION,
        max(r["query_kv_bytes"] for r in results),
    )
    return {
        "tokens": n,
        "insertions": n // 1024,
        "checksum": checksum,
        "tape_bytes": len(tape.data),
        "tape_plus_logical_kv_bytes": len(tape.data) + logical,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "correct": sum(r["correct"] for r in results),
        "asked": sample,
        "median_seconds": round(
            float(np.median([r["total_seconds"] for r in results])), 4
        ),
        "predictions": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tokens", type=int, default=N)
    p.add_argument("--sample", type=int, default=32)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.tokens % 1024 or not 1 <= args.sample <= args.tokens // 1024 <= N // 1024:
        p.error("Use a multiple of 1024 up to 4M, one record per 1024 tokens")
    if args.out.exists():
        p.error("Choose a new result path")
    mx.set_cache_limit(64 << 20)
    result = run(*load_model(args.model), args.tokens, args.sample)
    print({k: v for k, v in result.items() if k != "predictions"})
    args.out.write_text(json.dumps(result, indent=2) + "\n")
