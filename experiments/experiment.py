"""Measure exact greedy recall after one streaming pass through Qwen2.5."""

import argparse
import json
import random
import resource
import sys
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import numpy as np

from native import CHUNK, DEFAULT_MODEL, Stream, generate, load_model, save_state

MILESTONES = (65536, 262144, 524288, 1048576, 2097152, 4194304)


@dataclass(frozen=True)
class Probe:
    position: int
    label: str
    value: str

    def sentence(self):
        return f"\nThe access code for {self.label} is {self.value}.\n"

    def prefix(self):
        return f"\nThe access code for {self.label} is "

    def prompt(self):
        return f"\nQuestion: What is the access code for {self.label}?\nAnswer: The access code for {self.label} is "


def probes(length, seed, count):
    rng = random.Random(seed)
    # Separate probe generation from the filler RNG. Random offsets include
    # ordinary chunk boundaries. No positions are passed to the selector.
    names = rng.sample(
        [
            "Raven",
            "Cedar",
            "Falcon",
            "Maple",
            "Aurora",
            "Aspen",
            "Winter",
            "Birch",
            "Atlas",
            "Robin",
            "Delta",
            "Eagle",
            "Spring",
            "Hazel",
            "Willow",
            "Jasper",
        ],
        count,
    )
    codes = rng.sample(range(100000, 1000000), count)
    points = (
        (0.007, 0.083, 0.38, 0.58, 0.91)
        if count == 5
        else tuple((i + 0.5) / count for i in range(count))
    )
    return [
        Probe(max(0, int(length * p) + rng.randrange(-48, 49)), name, str(code))
        for p, name, code in zip(points, names, codes, strict=True)
    ]


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def blocks(tok, length, seed, records):
    """One block at a time. The generator overwrites individual spans, once."""
    rng = random.Random(seed + 7143)
    fields = [
        [
            "The morning",
            "The evening",
            "The night",
            "The afternoon",
            "The early",
            "The weekend",
        ],
        [
            " team",
            " crew",
            " shift",
            " supervisor",
            " inspector",
            " manager",
            " assistant",
        ],
        [
            " checked",
            " reviewed",
            " counted",
            " replaced",
            " sorted",
            " inspected",
            " moved",
            " cleaned",
        ],
        [
            " the wooden",
            " the spare",
            " the new",
            " the old",
            " the blue",
            " the green",
            " the damaged",
        ],
        [
            " crates",
            " cables",
            " boxes",
            " chairs",
            " tools",
            " lights",
            " shelves",
            " batteries",
        ],
        [" near the", " behind the", " under the", " beside the", " inside the"],
        [
            " warehouse",
            " station",
            " gate",
            " bridge",
            " dock",
            " factory",
            " workshop",
            " office",
        ],
        [
            " before lunch.\n",
            " after dinner.\n",
            " before sunrise.\n",
            " this morning.\n",
            " at sunset.\n",
        ],
    ]
    choices = [[encode(tok, s) for s in col] for col in fields]
    overrides = {}
    for rec in records:
        for pos, v in enumerate(encode(tok, rec.sentence()), rec.position):
            if pos in overrides or pos >= length:
                raise ValueError("Invalid or overlapping probe")
            overrides[pos] = v
    buffer = []
    for offset in range(0, length, CHUNK):
        while len(buffer) < CHUNK:
            for values in choices:
                buffer.extend(rng.choice(values))
        ids = buffer[:CHUNK]
        del buffer[:CHUNK]
        for i in range(CHUNK):
            if offset + i in overrides:
                ids[i] = overrides.pop(offset + i)
        yield ids


def test(model, tok, state, records):
    rows = []
    for r in records:
        q = encode(tok, r.prompt())
        result = tok.decode(generate(model, state, q, 6))
        completion = tok.decode(generate(model, state, encode(tok, r.prefix()), 6))
        rows.append(
            {
                "label": r.label,
                "offset": r.position,
                "expected": r.value,
                "actual": result,
                "completion": completion,
                "completion_correct": completion == r.value,
                "correct": result == r.value,
            }
        )
    return rows


def run(model, tok, args, source=blocks):
    seed = args.seed
    records = probes(args.tokens, seed, args.probes)
    stream = Stream(model, args.policy)
    fingerprint = sha256()
    # Diagnostic trace for the scorer only. Neither push() nor generate()
    # receives offsets, expected values, labels or any history from this trace.
    positions = np.array([], dtype=np.int64)
    spent = 0
    last = time.monotonic()
    for ids in source(tok, args.tokens, seed, records):
        fingerprint.update(np.asarray(ids, dtype="<u4").tobytes())
        before = stream.seen
        retained = stream.push(ids)
        n = stream.seen
        positions = np.concatenate([positions, np.arange(before, n)])[retained]
        if n in MILESTONES or n == args.tokens:
            spent += time.monotonic() - last
            ready = [r for r in records if r.position + 32 <= n]
            if n == args.tokens and args.save:
                save_state(stream.state, args.save)
            answers = test(model, tok, stream.state, ready)
            for r, row in zip(ready, answers, strict=True):
                span = set(
                    range(r.position, r.position + len(encode(tok, r.sentence())))
                )
                row["kept_tokens"] = len(span.intersection(positions))
                row["span_tokens"] = len(span)
            print(
                json.dumps(
                    {
                        "background": source.__name__,
                        "input_sha256": fingerprint.hexdigest(),
                        "tokens": n,
                        "seed": seed,
                        "policy": args.policy,
                        "model": args.model.name,
                        "probes": args.probes,
                        "max_kv_bytes": stream.peak_kv,
                        "selector_bytes": stream.peak_selector,
                        "retained_kv_bytes": stream.state.nbytes,
                        "peak_mlx_bytes": mx.get_peak_memory(),
                        "rss_bytes": resource.getrusage(0).ru_maxrss,
                        "ingest_seconds": round(spent, 3),
                        "tokens_per_second": round(n / spent, 1),
                        "correct": sum(row["correct"] for row in answers),
                        "asked": len(answers),
                        "completion_correct": sum(
                            row["completion_correct"] for row in answers
                        ),
                        "answers": answers,
                    }
                ),
                flush=True,
            )
            last = time.monotonic()
        elif n % 65536 == 0 or n in (1024, 8192):
            print(
                f"{n:,} tokens | {n / (spent + time.monotonic() - last):.1f} tok/s | {stream.peak_kv:,} B",
                file=sys.stderr,
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--policy", choices=("rare", "recent"), default="rare")
    ap.add_argument("--tokens", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--probes", type=int, choices=range(1, 17), default=5)
    ap.add_argument(
        "--save", type=Path, help="Export only the final KV, never the input or sketch"
    )
    args = ap.parse_args()
    if args.save and (args.save.exists() or args.save.suffix != ".safetensors"):
        ap.error("Choose a new .safetensors file")
    if args.save and not args.save.parent.is_dir():
        ap.error("Output directory does not exist")
    if args.tokens < 4096 or args.tokens % CHUNK:
        ap.error("Use at least 4096 tokens in blocks of 128")
    mx.set_cache_limit(64 << 20)
    try:
        model, tok = load_model(args.model)
    except FileNotFoundError as exc:
        ap.error(str(exc))
    run(model, tok, args)


if __name__ == "__main__":
    main()
