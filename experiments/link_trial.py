"""Compare two resolution rules on frozen updates, refusals and conflict controls."""

import argparse
import json
import random
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from bridge_reader import Entry, answer
from bridge_trial import CASES, NEGATIVE, NOW, POSITIVE, SEED, Memo, evaluate, prepare
from contrast_memory_eval import digest
from current_link import resolve
from span_reader import VOCAB, WEIGHTS, SpanReader

EXTRA = (
    "withdrawal",
    "canceled_detail",
    "simultaneous",
    "assistant_withdrawal",
    "future_withdrawal",
)
FRESH = CASES.with_name("bridges2.json")
METHODS = {
    "direct": lambda r, e, q, t: answer(r, e, q, t, mode="direct"),
    "join": answer,
    "current": resolve,
}


def controls(case, index):
    order, entries, q = prepare(case, index, "original")
    one, two = order.index(0), order.index(1)
    tie = list(entries)
    tie[one] = replace(entries[one], stamp=entries[two].stamp)
    yield "simultaneous", tie, q
    for v in EXTRA:
        if v == "simultaneous":
            continue
        role = "assistant" if v == "assistant_withdrawal" else "user"
        date = "2024/03/15 (Fri) 14:00" if v == "future_withdrawal" else NOW
        text = f"My assignment to {case['new']} has ended."
        if v == "canceled_detail":
            text = f"The information that {case['new']} provided about {case['after']} is no longer true."
        updated = list(entries) + [Entry(date, role, text)]
        random.Random(SEED + index).shuffle(updated)
        yield v, updated, q


def run(reader, cases):
    rows = {k: [] for k in METHODS}
    changes = {k: [] for k in METHODS}
    pairs = 0
    for i, c in enumerate(cases):
        cache = Memo(reader)
        for name, fn in METHODS.items():
            answers = {}
            for v in POSITIVE + NEGATIVE:
                _, entries, q = prepare(c, i, v)
                answers[v] = fn(cache, entries, q, NOW)
            rows[name].append(answers)
            changes[name].append(
                {v: fn(cache, entries, q, NOW) for v, entries, q in controls(c, i)}
            )
        pairs += len(cache.items)
        print(i + 1, len(cases), pairs, flush=True)
    raw = json.dumps([rows, changes], default=asdict, sort_keys=True).encode()
    frozen = sha256(raw).hexdigest()
    results = evaluate(cases, rows)
    for method in METHODS:
        counts = Counter()
        for i, (case, extras) in enumerate(zip(cases, changes[method], strict=True)):
            # Original correctness is scored above. Harmless updates must leave
            # the actual answer and underlying source spans unchanged, even under reordering.
            _, original, _ = prepare(case, i, "original")
            base = rows[method][i]["original"]

            def fingerprint(out, es):
                if out is None:
                    return None
                return out.text, [(es[p.index], p.start, p.end) for p in out.support]

            for v, entries, _ in controls(case, i):
                pred = extras[v]
                if v in ("assistant_withdrawal", "future_withdrawal"):
                    counts[v] += fingerprint(pred, entries) == fingerprint(
                        base, original
                    )
                else:
                    counts[v] += pred is None
        results[method]["controls"] = counts
    return {
        "cases": len(cases),
        "predictions_sha256": frozen,
        "independent_pairs": pairs,
        "results": results,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    start = perf_counter()
    mx.set_cache_limit(16 << 20)
    source = FRESH if args.fresh else CASES
    cases = json.loads(source.read_bytes())
    if len(cases) != (40 if args.fresh else 24):
        raise ValueError("Incomplete fixture")
    result = run(SpanReader(args.reader), cases)
    result.update(
        seconds=perf_counter() - start,
        mlx=mx.__version__,
        weights=WEIGHTS,
        vocab=VOCAB,
        fixture=digest(source),
        code={
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "current_link",
                "link_trial",
                "bridge_trial",
                "bridge_reader",
                "span_reader",
                "turn_calendar",
                "elapsed_time",
            )
        },
    )
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
