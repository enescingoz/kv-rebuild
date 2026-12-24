"""Compare dated quotes after matching the subject of each report."""

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from contrast_memory import concepts
from contrast_memory_eval import digest
from memory_qa import units
from relation_index import WEIGHTS as BGE
from relation_index import encoder
from report_pairs import FIXTURES, SEED, measure, run_case
from report_reader import REVOKE, Quote, eligible
from span_reader import WEIGHTS, SpanReader
from time_check import fingerprint
from turn_calendar import timestamp

METHODS = ("single", "nearest", "supported", "strict")


class Features:
    """Caches are discarded between histories. Each input is scored independently."""

    def __init__(self, reader, model):
        self.vector = lru_cache(maxsize=128)(lambda s: model([s])[0])
        self.quote = lru_cache(maxsize=128)(lambda q, s: reader.spans(q, [s]))


@dataclass(frozen=True)
class Candidate:
    quote: Quote
    vector: np.ndarray
    terms: frozenset


def extract(question, records, now, cache, unused):
    q = cache.vector(question)
    terms = set(concepts(question))
    ids = eligible(records, now)
    ids.sort(key=lambda j: -len(terms & set(concepts(records[j]["text"]))))
    candidates = []
    for i in ids[:10]:
        body = records[i]["text"]
        hits = cache.quote(question, body)
        if not hits:
            continue
        span = hits[0]
        if not units(body[span.start : span.end]):
            continue
        v = cache.vector(body)
        keys = frozenset(concepts(body))
        shared = len(terms & keys) / max(1, len(terms))
        sim = float(q @ v)
        if not np.isfinite(sim) or not np.isfinite(span.margin):
            raise ValueError("Invalid model output")
        score = sim + 0.12 * shared
        candidates.append(
            Candidate(Quote(i, span.start, span.end, span.margin, score), v, keys)
        )
    return candidates


def related(a, b):
    common = len(a.terms & b.terms)
    return float(a.vector @ b.vector) + 0.05 * min(common, 3)


def select(candidates, policy):
    if policy not in METHODS:
        raise ValueError("Invalid policy")
    if not candidates:
        return []
    if policy == "single":
        return [max(candidates, key=lambda s: s.quote.relevance)]
    best = max(s.quote.relevance for s in candidates)
    if policy == "nearest":
        return [s for s in candidates if s.quote.relevance >= best - 0.065]

    # A corroborating statement supplies a subject, never its reported value.
    def quality(x):
        support = max(
            (related(x, y) + y.quote.relevance for y in candidates if y is not x),
            default=0,
        )
        return x.quote.relevance + 0.24 * support

    anchor = max(candidates, key=quality)
    if anchor.quote.relevance < (0.69 if policy == "strict" else 0.57):
        return []
    minimum = 0.75 if policy == "strict" else 0.68
    chosen = []
    for c in candidates:
        if c is anchor or (
            related(anchor, c) >= minimum and c.quote.relevance >= best - 0.155
        ):
            chosen.append(c)
    return chosen


def choose(records, now, candidates, direction, policy):
    if direction not in ("first", "last"):
        raise ValueError("Unknown report direction")
    allowed = set(eligible(records, now))
    if any(c.quote.index not in allowed for c in candidates):
        raise ValueError("Ineligible quote")
    chosen = select(candidates, policy)
    if not chosen:
        return None

    def date(i):
        return timestamp(records[i]["date"])

    edge = (min if direction == "first" else max)(date(c.quote.index) for c in chosen)
    group = [c.quote for c in chosen if date(c.quote.index) == edge]
    if (
        len({tuple(units(records[q.index]["text"][q.start : q.end])) for q in group})
        > 1
    ):
        return None
    if any(
        (date(j) == edge or direction == "last" and date(j) > edge)
        and REVOKE.search(records[j]["text"])
        for j in allowed
    ):
        return None
    # Once the appropriate date is fixed, don't fall back to an older value
    # when the corresponding source fails extraction.
    source = max(group, key=lambda q: q.relevance)
    if source.margin <= (0 if policy == "strict" else -3):
        return None
    return source


def run(a):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(16 << 20)
    start = perf_counter()
    model = encoder(a.encoder)
    reader = SpanReader(a.reader)
    entries = json.loads(a.fixtures.read_bytes())
    results = []
    for i, item in enumerate(entries):
        x = {k: item[k] for k in ("reports", "distractors", "question", "paraphrase")}
        results.append(
            run_case(
                i,
                x,
                Features(reader, model),
                None,
                extract=extract,
                choose=choose,
                methods=METHODS,
            )
        )
        print(i + 1, len(entries), round(perf_counter() - start, 2), flush=True)
    frozen = fingerprint(results)
    return {
        "dataset": digest(a.fixtures),
        "stories": len(entries),
        "seed": SEED,
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "topic_reports",
                "report_pairs",
                "report_reader",
                "span_reader",
                "relation_index",
            )
        },
        "reader": WEIGHTS,
        "encoder": BGE,
        "outputs": frozen,
        "scores": measure(entries, results, METHODS),
        "seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixtures", type=Path, default=FIXTURES)
    for k in ("encoder", "reader", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use new output path")
    results = run(a)
    with a.out.open("x") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
