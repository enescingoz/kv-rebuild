"""Compare direct extraction, a dated join and supplied two-step questions."""

import argparse
import json
import random
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from bridge_reader import Entry, answer, key, value
from contrast_memory_eval import digest
from span_reader import VOCAB, WEIGHTS, SpanReader
from turn_calendar import timestamp

CASES = Path(__file__).with_name("fixtures") / "bridges.json"
NOW = "2024/03/12 (Tue) 14:00"
POSITIVE = ("original", "paraphrase", "order", "swap_time", "swap_property")
NEGATIVE = ("no_link", "no_destination", "assistant_only", "future_only")
SEED = 46274


def prepare(case, index, variant):
    """Apply controls to the fixture, withholding all internal event IDs from readers."""
    if variant not in POSITIVE + NEGATIVE:
        raise ValueError("Unknown control")
    rng = random.Random(SEED + index)
    days = rng.sample(range(10), 5)
    days[:2] = sorted(days[:2], reverse=variant == "swap_time")
    exposed = []
    for i, (role, body) in enumerate(case["events"]):
        if (variant == "no_link" and i < 2) or (variant == "no_destination" and i == 3):
            continue
        if variant == "swap_property" and i in (2, 3):
            a, b = ("before", "after") if i == 2 else ("after", "before")
            if body.count(case[a]) != 1:
                raise ValueError("Nonunique destination value")
            body = body.replace(case[a], case[b])
        if i == 3 and variant == "assistant_only":
            role = "assistant"
        day = 14 if variant == "future_only" and i == 3 else days[i]
        stamp = (datetime(2024, 3, 1, 10) + timedelta(days=day)).strftime(
            "%Y/%m/%d (%a) %H:%M"
        )
        exposed.append((i, Entry(stamp, role, body)))
    rng.shuffle(exposed)
    if variant == "order":
        exposed.reverse()
    question = case["paraphrase" if variant == "paraphrase" else "question"]
    return [j for j, _ in exposed], [e for _, e in exposed], question


class Memo:
    """Cache independent single-message scores within one test family only."""

    def __init__(self, reader):
        self.reader = reader
        self.items = {}

    def spans(self, question, texts):
        found = []
        for j, body in enumerate(texts):
            k = (question, body)
            if k not in self.items:
                self.items[k] = self.reader.spans(question, [body])
            found.extend(replace(h, record=j) for h in self.items[k])
        return sorted(found, key=lambda h: (-h.margin, h.record))


def evaluate(cases, rows):
    results = {}
    for method, trial in rows.items():
        counts = {k: Counter() for k in POSITIVE + NEGATIVE}
        families = 0
        for i, (case, outputs) in enumerate(zip(cases, trial, strict=True)):
            passed = True
            for v in POSITIVE + NEGATIVE:
                order, entries, _ = prepare(case, i, v)
                result = outputs[v]
                c = counts[v]
                c["cases"] += 1
                if result:
                    for link in result.support:
                        r = entries[link.index]
                        if r.role != "user" or timestamp(r.stamp) > timestamp(NOW):
                            raise ValueError("Unauthorized citation")
                    if value(entries, result.support[-1]) != result.text:
                        raise ValueError("Answer not recoverable")
                if v in NEGATIVE:
                    c["correct_refusals"] += result is None
                    c["false_answers"] += result is not None
                    passed &= result is None
                    continue
                expected = case[
                    "before" if v in ("swap_time", "swap_property") else "after"
                ]
                correct = result is not None and key(result.text) == key(expected)
                bridge = "old" if v == "swap_time" else "new"
                target = [0, 2] if v == "swap_time" else [1, 3]
                both = (
                    correct
                    and [order[p.index] for p in result.support] == target
                    and key(value(entries, result.support[0])) == key(case[bridge])
                )
                c["answered"] += result is not None
                c["exact"] += correct
                c["both_sources_exact"] += both
                passed &= correct if method == "direct" else both
            families += passed
        positive = sum((counts[k] for k in POSITIVE), Counter())
        negative = sum((counts[k] for k in NEGATIVE), Counter())
        results[method] = {
            "families": families,
            "positive": dict(positive),
            "negative": dict(negative),
            "variants": counts,
        }
    return results


def run(reader):
    cases = json.loads(CASES.read_bytes())
    if len(cases) != 24:
        raise ValueError("Expected all original families")
    rows = {m: [] for m in ("direct", "join", "plan")}
    pairs = 0
    for i, c in enumerate(cases):
        # A single source pair has no historical state or outputs from other pairs.
        cache = Memo(reader)
        for m, trials in rows.items():
            out = {}
            for v in POSITIVE + NEGATIVE:
                _, entries, q = prepare(c, i, v)
                plan = (c["first"], c["second"]) if m == "plan" else None
                out[v] = answer(cache, entries, q, NOW, mode=m, plan=plan)
            trials.append(out)
        pairs += len(cache.items)
        print(i + 1, len(cases), pairs, flush=True)
    raw = json.dumps(rows, default=asdict, sort_keys=True).encode()
    frozen = sha256(raw).hexdigest()
    return {
        "predictions_sha256": frozen,
        "independent_pairs": pairs,
        "results": evaluate(cases, rows),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    start = perf_counter()
    mx.set_cache_limit(16 << 20)
    results = run(SpanReader(args.reader))
    results.update(
        seconds=perf_counter() - start,
        mlx=mx.__version__,
        weights=WEIGHTS,
        vocab=VOCAB,
        fixture=digest(CASES),
        code={
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("bridge_trial", "bridge_reader", "span_reader")
        },
    )
    with args.out.open("x") as f:
        json.dump(results, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
