"""Swap only two date headers and keep the same message and prompt ordering."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from tokenizers import Tokenizer

from bounded_citations import read
from cited_reader import select
from cone import Tape
from dense_reference import digest
from longmemeval import prepare
from memory_qa import units
from native import DEFAULT_MODEL
from time_scope import rank
from time_stream import BASE, CASES, EARLY, LATE

STATEMENTS = (
    "The Cedar team badge is {}.",
    "The Juniper workshop is in {}.",
)


def evidence(tok, q, swap):
    question, first, second = CASES[q]
    lines = [STATEMENTS[q].format(s) for s in (first, second)]
    lines += [
        "The Maple team badge is white.",
        "The Pine workshop is in Madrid.",
        "A regional workshop starts soon.",
    ]
    sessions = [[{"role": "user", "content": s}] for s in lines]
    dates = ([LATE, EARLY] if swap else [EARLY, LATE]) + [BASE] * 3
    chunks = [x for x, _ in prepare(tok, dates, sessions)]
    tape = Tape.build(chunks)
    bounds = []
    offset = 0
    for x in chunks:
        bounds.append((offset, offset + len(x)))
        offset += len(x)
    hits = rank(sessions, dates, question, LATE)
    records = select(tape, tok, bounds, dates, sessions, hits, question)
    return hits, sorted(records, key=lambda r: r["session"])


def run(a):
    mx.set_cache_limit(16 << 20)
    reader = load(str(a.reader))
    tok = Tokenizer.from_file(str(a.tokenizer))
    cases = []
    for q, (question, first, second) in enumerate(CASES):
        for reverse in (False, True):
            frozen = None
            for swap in (False, True):
                hits, records = evidence(tok, q, swap)
                if reverse:
                    records.reverse()
                signature = (hits, [(r["session"], r["text"]) for r in records])
                if frozen and frozen != signature:
                    raise ValueError("Content or presentation order changed")
                frozen = signature
                result = read(reader, records, LATE, question)
                target = 0 if swap else 1
                sources = [s["session"] for s in result["sources"]]
                correct = units(result["text"]) == units(first if swap else second)
                cases.append(
                    {
                        "question": q,
                        "reverse": reverse,
                        "swap": swap,
                        "hits": hits,
                        "target": target,
                        "status": result["status"],
                        "sources": sources,
                        "prediction": result["text"],
                        "exact": correct,
                        "cited": target in sources,
                    }
                )
    return {
        "cases": cases,
        "sha256": {
            "tokenizer": digest(a.tokenizer),
            "reader": digest(a.reader / "model.safetensors"),
        },
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "time_swap",
                "time_stream",
                "time_scope",
                "bounded_citations",
                "cited_reader",
            )
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_MODEL / "tokenizer.json")
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new report name")
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(sum(x["exact"] for x in report["cases"]))
