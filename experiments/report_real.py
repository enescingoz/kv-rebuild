"""Test report selection over all 500 timestamp-restricted LongMemEval-S inputs."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx

from contrast_memory_eval import digest, stream
from longmemeval import DATA_SHA
from report_reader import POLICIES, RANK, decide, prediction, ranker, read
from span_reader import WEIGHTS, SpanReader
from time_check import checked_pack, fingerprint
from time_trial import score


def run(a):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(24 << 20)
    start = perf_counter()
    cases = checked_pack(a.pack, a.manifest)["samples"]
    reader, model = SpanReader(a.reader), ranker(a.ranker)
    decisions = []
    times = []
    for j, c in enumerate(cases):
        t0 = perf_counter()
        question = c["question"]
        direction = (
            "first"
            if re.search(
                r"\b(?:originally|initially|earliest|first reported|first mentioned)\b",
                question,
                re.IGNORECASE,
            )
            else "last"
        )
        records, now = c["records"], c["date"]
        spans = read(question, records, now, reader, model)
        decisions.append(
            {
                p: prediction(records, decide(records, now, spans, direction, p))
                for p in POLICIES
            }
        )
        times.append(perf_counter() - t0)
        if (j + 1) % 25 == 0:
            print(j + 1, round(perf_counter() - start, 2), flush=True)
    frozen = fingerprint(decisions)
    if digest(a.data) != DATA_SHA:
        raise ValueError("Wrong reference")
    scores = defaultdict(lambda: defaultdict(Counter))
    categories = defaultdict(lambda: defaultdict(Counter))
    for ref, c, replies in zip(stream(a.data), cases, decisions, strict=True):
        for p in POLICIES:
            group, measured = score(ref, c, replies[p], True)
            scores[group][p].update(measured)
            if group == "eligible":
                categories[ref["question_type"]][p].update(measured)
    return {
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("report_real", "report_reader", "span_reader", "time_trial")
        },
        "answers_sha256": frozen,
        "data": DATA_SHA,
        "pack": digest(a.pack),
        "reader": WEIGHTS,
        "ranker": RANK,
        "rows": len(decisions),
        "median_read_s": median(times),
        "scores": scores,
        "categories": categories,
        "elapsed_s": perf_counter() - start,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("reader", "ranker", "data", "pack", "manifest", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    a = cli.parse_args()
    if a.out.exists():
        cli.error("Use a new output path")
    result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
