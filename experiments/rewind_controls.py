"""Test if rewinding helps short-name generation against stronger reading controls."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from alias_challenge import make_aliases as original
from alias_replication import make_aliases as replication
from check_seek import N, step
from dense_reference import digest
from native import DEFAULT_MODEL, SINK, State, load_model
from pages import STEP, TAIL
from rewind import answer, rewind
from rewind_reference import identity
from rewind_trial import compact, prepare_engine
from semantic import PassageModel
from stream_ranker import StreamRanker

METHODS = ("compact", "bare", "framed", "visible", "full", "no_note")


def read_state(model, tape, span, method):
    a, b = span
    if method in ("compact", "full"):
        cursor = rewind(model, tape, b)
        return compact(cursor, span) if method == "compact" else cursor.cache
    if method == "no_note":
        return State()
    if method == "visible":
        # The same opening anchors and IDs present in the pre-eviction KV.
        # One pass omits hidden information that entered through earlier layers.
        block_start = (b - 1) // STEP * STEP
        start = max(SINK, block_start - TAIL)
    elif method == "bare":
        start = a
    elif method == "framed":
        # Include the newline, comment mark and space tokenized by the fixture.
        start = a - 3
    else:
        raise ValueError("Unknown method")
    ids = np.concatenate([tape.read(0, SINK), tape.read(start, b)])
    return step(model, State(), ids)[1]


def check(model, tok, tape, span, question, method):
    start = perf_counter()
    state = read_state(model, tape, span, method)
    reply = answer(model, tok, state, question)
    return {**reply, "seconds": perf_counter() - start, "positions": state.size}


def trial(model, tok, encoder, ranker, fixture, model_path):
    tape, cases = fixture(tok, N)
    engine, size = prepare_engine(model, tok, tape, encoder, ranker)
    rows = []
    for i, case in enumerate(cases):
        start = perf_counter()
        hits = engine.find(case.question)
        row = {"spans": hits, "search_s": perf_counter() - start, "methods": {}}
        if len(hits) == 1:
            order = i % len(METHODS)
            for method in METHODS[order:] + METHODS[:order]:
                row["methods"][method] = check(
                    model, tok, tape, hits[0], case.question, method
                )
        rows.append(row)
        if (i + 1) % 8 == 0:
            print(fixture.__module__, i + 1, flush=True)
    for case, row in zip(cases, rows, strict=True):
        row["correct_span"] = case.evidence == row["spans"]
        row["expected"] = case.answer
        for v in row["methods"].values():
            v["correct"] = v["name"].casefold() == case.answer.casefold()
    summary = {}
    for method in METHODS:
        present = [r for r in rows if method in r["methods"]]
        summary[method] = {
            "correct": sum(r["methods"][method]["correct"] for r in present),
            "supported": sum(
                r["methods"][method]["correct"] and r["correct_span"] for r in present
            ),
            "median_s": median(
                r["search_s"] + r["methods"][method]["seconds"] for r in present
            )
            if present
            else None,
        }
    return {
        "identity": identity(model_path, tape, 6),
        "index_bytes": size,
        "rows": rows,
        "correct_spans": sum(r["correct_span"] for r in rows),
        "summary": summary,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for k in ("dense", "reranker", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Choose a fresh output path")
    mx.set_cache_limit(32 << 20)
    ranker = StreamRanker(args.reranker)
    model, tok = load_model(args.model)
    encoder = PassageModel(args.dense)
    report = {
        "encoder_sha256": digest(args.dense / "model.safetensors"),
        "ranker_sha256": digest(args.reranker / "model.safetensors"),
    }
    for fixture in (replication, original):
        report[fixture.__module__] = trial(
            model, tok, encoder, ranker, fixture, args.model
        )
        print(fixture.__module__, report[fixture.__module__]["summary"], flush=True)
    report["peak_mlx_bytes"] = mx.get_peak_memory()
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
