"""Run one-pass KV retention, then grade prompts against the sealed cache."""

import argparse
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import numpy as np

from controls import code_blocks, growing
from experiment import Probe, blocks, encode, probes, run
from native import BYTES_PER_POSITION, DEFAULT_MODEL, SINK, load_model
from pages import STEP, WIDTH, PagedStream

# The first three 32-bit words of the frozen pages.py commit. No seed search.
SEEDS = (0x0D13FB0C, 0xEC27BDB6, 0x0429B7FD)
NAMES = [
    "Lisbon",
    "Warsaw",
    "Sydney",
    "Paris",
    "Delhi",
    "Athens",
    "London",
    "Tokyo",
    "Denver",
    "Miami",
    "Boston",
    "Moscow",
    "Rome",
    "Madrid",
    "Vienna",
    "Dublin",
    "Prague",
    "Berlin",
    "Lima",
    "Dallas",
    "Bristol",
    "Seattle",
    "Munich",
    "Cairo",
    "Seoul",
    "Oslo",
    "Toronto",
    "Helsinki",
    "Zurich",
    "Chicago",
    "Beijing",
    "Houston",
]
COLORS = [
    "orange",
    "magenta",
    "amber",
    "indigo",
    "white",
    "black",
    "red",
    "blue",
    "green",
    "pink",
    "yellow",
    "bronze",
    "silver",
    "gold",
    "violet",
    "purple",
]


@dataclass(frozen=True)
class Shipment(Probe):
    def sentence(self):
        return f"\n# Shipment reference assigned to {self.label}: {self.value}.\n"

    def prompt(self):
        return f"\nQuestion: Which shipment reference was assigned to {self.label}?\nAnswer: "


@dataclass(frozen=True)
class Color(Probe):
    def sentence(self):
        return f"\nThe color for {self.label} is{self.value}.\n"

    def prompt(self):
        return f"\nQuestion: Which color is assigned to {self.label}?\nAnswer: The color for {self.label} is"


def records(case, length, seed, count):
    if case in ("python", "template"):
        rows = probes(length, seed, count)
        return rows, rows
    rng = random.Random(seed)
    names = rng.sample(NAMES, count)
    if case == "updates":
        names += rng.sample(names, count)
    values = rng.sample(range(100000, 1000000), len(names))
    cls = Probe
    if case == "shipment":
        cls = Shipment
        values = [
            rng.randrange(10 ** (digits - 1), 10**digits)
            for digits in ([5, 7, 8, 6] * 4)
        ]
    if case == "colors":
        cls = Color
        values = [" " + c for c in rng.sample(COLORS, count)]
    rows = [
        cls(
            int(length * (i + 0.5) / len(names)) + rng.randrange(-48, 49),
            name,
            str(value),
        )
        for i, (name, value) in enumerate(zip(names, values, strict=True))
    ]
    return rows, rows[-count:]


def cases(suite):
    if suite == "reference":
        for case in ("python", "template"):
            for count in (5, 16):
                yield case, 8192, 10719, count
        yield "template", 65536, 10719, 16
    if suite == "seeds":
        for seed in SEEDS:
            yield "python", 8192, seed, 16
    if suite == "stress":
        for case, count in [
            ("updates", 8),
            ("shipment", 16),
            ("overload", 32),
            ("colors", 16),
        ]:
            yield case, 8192, SEEDS[0], count


def ingest(model, tok, source, length, seed, rows):
    stream = PagedStream(model, tok)
    digest = sha256()
    start = time.monotonic()
    for block in source(tok, length, seed, rows):
        digest.update(np.asarray(block, dtype="<u4").tobytes())
        for j in range(0, len(block), STEP):
            stream.push(block[j : j + STEP], final=stream.seen + STEP == length)
        if stream.seen % 65536 == 0:
            print(f"Processed {stream.seen:,} tokens", file=sys.stderr, flush=True)
    if stream.seen != length:
        raise RuntimeError("Incomplete stream")
    reader = stream.seal()
    # Offsets are for diagnostics only. They never enter Reader.
    return (
        reader,
        sorted(stream.bank),
        {
            "input_sha256": digest.hexdigest(),
            "write_peak_bytes": stream.peak,
            "sealed_bytes": reader.nbytes,
            "pages": len(reader.pages),
            "ingest_seconds": round(time.monotonic() - start, 3),
        },
    )


def evaluate(model, tok, case, length, seed, count, extra=False):
    mx.reset_peak_memory()
    rows, targets = records(case, length, seed, count)
    source = blocks if case == "template" else code_blocks
    reader, offsets, data = ingest(model, tok, source, length, seed, rows)
    styles = ["question"]
    if extra and case in ("python", "template"):
        styles += ["reworded", "newest"]
    predictions = []
    peak = 0
    for style in styles:
        for r in targets:
            prompt = r.prompt()
            if style == "reworded":
                prompt = f"\nWhat six digits unlock {r.label}?\nAnswer: "
            ids = encode(tok, prompt)
            # For variable-length tasks all questions use the same generation
            # limit. Extract the leading number or word after decoding.
            limit = 8 if case in ("shipment", "colors") else 6
            reply, picks = reader.answer(
                model, tok, ids, limit, newest=style == "newest"
            )
            n = SINK + WIDTH * len(picks) + len(ids) + limit - 1
            peak = max(peak, reader.nbytes + BYTES_PER_POSITION * n)
            actual = tok.decode(reply)
            if case in ("shipment", "colors"):
                pattern = r"[0-9]+" if case == "shipment" else r" [A-Za-z]+"
                match = re.match(pattern, actual)
                actual = match[0] if match else ""
            picked = offsets[picks[0]] if picks else None
            # All answer strings occur once within their record.
            sentence = encode(tok, r.sentence())
            value = encode(tok, r.value)
            where = next(
                i for i in range(len(sentence)) if sentence[i : i + len(value)] == value
            )
            at = r.position + where
            valid = [i for i in offsets if i <= at and at + len(value) <= i + WIDTH]
            predictions.append(
                {
                    "style": style,
                    "label": r.label,
                    "offset": r.position,
                    "expected": r.value,
                    "decoded": tok.decode(reply),
                    "correct": actual == r.value,
                    "stored": bool(valid),
                    "selected": picked in valid,
                    "page_start": picked,
                }
            )
    return {
        "case": case,
        "tokens": length,
        "seed": seed,
        "insertions": len(rows),
        "questions": len(targets),
        **data,
        "read_peak_bytes": peak,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "scores": {
            s: {
                key: sum(p[key] for p in predictions if p["style"] == s)
                for key in ("stored", "selected", "correct")
            }
            for s in styles
        },
        "predictions": predictions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--suite",
        choices=("reference", "seeds", "stress", "long", "compare"),
        default="reference",
    )
    parser.add_argument(
        "--extra", action="store_true", help="Also test rewording and routing disabled"
    )
    parser.add_argument("--tokens", type=int, default=4194304, help="For --suite long")
    parser.add_argument("--seed", type=int, default=20261223, help="For --suite long")
    args = parser.parse_args()
    if args.tokens < 4096 or args.tokens % 128:
        parser.error("Choose at least 4096 tokens, divisible by 128")
    runs = cases(args.suite)
    if args.suite == "long":
        runs = [("template", args.tokens, args.seed, 16)]
    mx.set_cache_limit(64 << 20)
    model, tok = load_model(args.model)
    if args.suite == "compare":
        for seed in (10719, *SEEDS):
            cfg = argparse.Namespace(
                tokens=8192,
                seed=seed,
                probes=16,
                policy="rare",
                model=args.model,
                save=None,
            )
            growing(model, tok, cfg, code_blocks)
            mx.reset_peak_memory()
            run(model, tok, cfg, code_blocks)
        return
    for config in runs:
        result = evaluate(model, tok, *config, args.extra)
        print(json.dumps(result), flush=True)
        print(config, result["scores"], file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
