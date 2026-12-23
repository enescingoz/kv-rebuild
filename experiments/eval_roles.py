"""Compare frozen subject matchers on a fresh contrastive set or a development set."""

import argparse
import json
from dataclasses import asdict
from itertools import chain
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from alias_challenge import make_aliases
from alias_replication import make_aliases as replication
from ask_history import matches
from changed_events import fixture
from check_seek import N, source
from eval_events import digest
from event_memory import EventMemory, build_events
from evidence_cases import make_cases
from native import DEFAULT_MODEL
from ranked_roles import RankedRoles, TopicRanker
from semantic import PassageModel


def grade(reader, case):
    t = perf_counter()
    reply = reader.ask(case.question)
    elapsed = perf_counter() - t
    return {
        "reply": asdict(reply),
        "ms": round(1000 * elapsed, 3),
        "correct": matches(reply.answer, case.answer),
        "supported": set(case.evidence).issubset(reply.evidence),
    }


def summary(rows, method):
    matches = [r[method] for r in rows]
    times = [r["ms"] for r in matches]
    return {
        "n": len(rows),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "correct_with_evidence": sum(r["correct"] and r["supported"] for r in matches),
        "unknown": sum(r["reply"]["answer"] == "Unknown" for r in matches),
    }


def compare(tape, cases, tok, encoder, ranker, *, both=False):
    before = perf_counter()
    blob = build_events(tok, tape, encoder)
    reader = EventMemory(tok, tape, blob, encoder)
    ranked = RankedRoles(reader, ranker)
    ready = perf_counter()
    rows = []
    methods = {"bge": reader, "reranked": ranked}
    if both:
        methods["both"] = RankedRoles(reader, ranker.bidirectional)
    for i, case in enumerate(cases):
        keys = list(methods)
        shift = i % len(keys)
        order = keys[shift:] + keys[:shift]
        rows.append({**asdict(case), **{k: grade(methods[k], case) for k in order}})
    return {
        "tokens": tape.size,
        "archive_bytes": len(tape.data),
        "index_bytes": len(blob),
        "index_s": ready - before,
        "candidates": reader.candidates,
        "types": {
            kind: {
                name: summary([r for r in rows if r["kind"] == kind], name)
                for name in methods
            }
            for kind in sorted({r["kind"] for r in rows})
        },
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--dense", type=Path, required=True)
    p.add_argument("--reranker", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--set",
        choices=("challenge", "development", "replication"),
        default="challenge",
    )
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Choose a new file in an existing directory")
    mx.set_cache_limit(64 << 20)
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    encoder = PassageModel(args.dense)
    ranker = TopicRanker(args.reranker)
    paths = [
        "ranked_roles.py",
        "event_memory.py",
        "alias_challenge.py",
        "paired_aliases.py",
        "eval_roles.py",
    ]
    results = {}
    if args.set == "replication":
        paths.append("alias_replication.py")
        tape, cases = replication(tok)
        results["replication"] = compare(tape, cases, tok, encoder, ranker, both=True)
    elif args.set == "challenge":
        tape, cases = make_aliases(tok)
        results["challenge"] = compare(tape, cases, tok, encoder, ranker)
    else:
        for name in ("dev", "test"):
            tape, cases = make_cases(tok, split=name, plain=True)
            results[name] = compare(tape, cases, tok, encoder, ranker)
        background = np.fromiter(
            chain.from_iterable(source(tok, "python", N)), dtype="<u4", count=N
        )
        for changed in (False, True):
            tape, cases = fixture(tok, background, changed)
            results["changed" if changed else "original"] = compare(
                tape, cases, tok, encoder, ranker
            )
    report = {
        "set": args.set,
        "code": {k: digest(Path(__file__).with_name(k)) for k in paths},
        "weights": {
            k: digest(v / "model.safetensors")
            for k, v in [("dense", args.dense), ("reranker", args.reranker)]
        },
        "peak_mlx_bytes": mx.get_peak_memory(),
        "results": results,
    }
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print({key: r["types"] for key, r in results.items()})


if __name__ == "__main__":
    main()
