"""Swap only report dates and presentation order in paired fact updates."""

import argparse
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from contrast_memory_eval import digest
from memory_qa import units
from report_reader import POLICIES, RANK, decide, prediction, ranker, read
from span_reader import WEIGHTS, SpanReader
from time_check import fingerprint

FIXTURES = Path(__file__).with_name("fixtures") / "reports.json"
SEED = 96343


def stamp(day):
    return datetime(2025, 1, day, 9).strftime("%Y/%m/%d (%a) %H:%M")


def row(ident, date, text, role="user"):
    return {
        "session": ident,
        "turn": 0,
        "date": stamp(date),
        "text": text,
        "role": role,
    }


def build(messages, days, ids, flip, reverse, control):
    order = list(days)
    if flip:
        order[0], order[1] = order[1], order[0]
    if control == "tie":
        order[1] = order[0]
    earlier = min(order[:2])
    later = max(order[:2])
    rows = [row(i, d, t) for i, d, t in zip(ids, order, messages, strict=True)]
    if control == "missing":
        rows = rows[2:]
    elif control == "withdrawn":
        rows.append(
            row(3001, 28, "I retract my last report. I don't know the correct answer.")
        )
    elif control == "before":
        rows.append(row(3002, 1, messages[order.index(later)], "assistant"))
    elif control != "tie" and control != "normal":
        raise ValueError("Unknown control")
    # An assistant echo is never a source for a personal report.
    if reverse:
        rows.reverse()
    return rows, stamp(earlier if control == "before" else 29)


def run_case(i, item, reader, model, *, extract=read, choose=decide, methods=POLICIES):
    rng = random.Random(SEED + i)
    messages = item["reports"] + item["distractors"]
    if len(messages) != 4 or len(set(messages)) != 4 or len(item["reports"]) != 2:
        raise ValueError("Need two reports and two distractors")
    ids = rng.sample(range(1, 999), 4)
    days = rng.sample(range(2, 27), 4)
    replies = []
    for kind in ("question", "paraphrase"):
        for control in ("normal", "missing", "tie", "withdrawn", "before"):
            for flip in (False, True) if control in ("normal", "before") else (False,):
                for reverse in (False, True) if control == "normal" else (False,):
                    records, now = build(messages, days, ids, flip, reverse, control)
                    quotes = extract(item[kind], records, now, reader, model)
                    for direction in (
                        ("first", "last") if control == "normal" else ("last",)
                    ):
                        answers = {}
                        for method in methods:
                            q = choose(records, now, quotes, direction, method)
                            phrase = prediction(records, q)["text"]
                            source = None
                            if q is not None:
                                r = records[q.index]
                                source = (
                                    ids.index(r["session"])
                                    if r["session"] in ids
                                    else -1
                                )
                                if (
                                    source < 0
                                    or r["role"] != "user"
                                    or phrase != messages[source][q.start : q.end]
                                ):
                                    raise ValueError("Invalid source")
                            answers[method] = (source, phrase)
                        replies.append(
                            (kind, control, flip, reverse, direction, answers)
                        )
    return days[:2], replies


def measure(items, frozen, methods=POLICIES):
    results = {}
    for method in methods:
        totals = Counter()
        for item, (days, rows) in zip(items, frozen, strict=True):
            truth = item["answers"]
            if (
                len(truth) != 2
                or units(truth[0]) == units(truth[1])
                or not all(
                    a in r and units(a)
                    for a, r in zip(truth, item["reports"], strict=True)
                )
            ):
                raise ValueError("Invalid pair label")
            first = days.index(min(days))
            per = Counter()
            by_order = {}
            for kind, control, flip, reverse, direction, answers in rows:
                source, phrase = answers[method]
                if control == "normal":
                    target = first ^ int(flip) ^ int(direction == "last")
                    good = bool(
                        source == target and units(phrase) == units(truth[target])
                    )
                    per[kind] += good
                    per[direction] += good
                    per["wrong_report"] += int(source == 1 - target)
                    per["wrong_subject"] += int(source in (2, 3))
                    per["declined"] += int(source is None)
                    per["right_source_imprecise"] += int(source == target and not good)
                    key = (kind, flip, direction)
                    if reverse:
                        per["presentation_changes"] += int(
                            by_order[key] != (source, phrase)
                        )
                    by_order[key] = (source, phrase)
                elif control == "before":
                    target = first ^ int(flip)
                    per[control] += int(
                        source == target and units(phrase) == units(truth[target])
                    )
                else:
                    per[control] += int(source is None)
            if (
                sum(
                    per[k]
                    for k in (
                        "first",
                        "last",
                        "wrong_report",
                        "wrong_subject",
                        "declined",
                        "right_source_imprecise",
                    )
                )
                != 16
            ):
                raise ValueError("Incomplete pair")
            per["question_family"] = int(per["question"] == 8)
            per["paraphrase_family"] = int(per["paraphrase"] == 8)
            per["both_families"] = int(per["question"] == per["paraphrase"] == 8)
            per["all_controls"] = int(
                per["before"] == 4
                and all(per[k] == 2 for k in ("tie", "missing", "withdrawn"))
            )
            per["all_checks"] = per["both_families"] * per["all_controls"]
            totals.update(per)
        results[method] = dict(totals)
    return results


def run(a):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(16 << 20)
    started = perf_counter()
    reader, model = SpanReader(a.reader), ranker(a.ranker)
    items = json.loads(a.fixtures.read_bytes())
    outputs = []
    for i, item in enumerate(items):
        sample = {
            k: item[k] for k in ("reports", "distractors", "question", "paraphrase")
        }
        outputs.append(run_case(i, sample, reader, model))
        print(i + 1, len(items), round(perf_counter() - started, 2), flush=True)
    frozen = fingerprint(outputs)
    return {
        "dataset": digest(a.fixtures),
        "seed": SEED,
        "stories": len(items),
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("report_pairs", "report_reader", "span_reader")
        },
        "ranker": RANK,
        "reader": WEIGHTS,
        "outputs": frozen,
        "scores": measure(items, outputs),
        "seconds": perf_counter() - started,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixtures", type=Path, default=FIXTURES)
    for k in ("ranker", "reader", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Output exists")
    result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
