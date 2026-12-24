"""Compare extractive answers and deferral policies with a frozen dated evidence pack."""

import argparse
import json
import math
import os
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx

from check_seek import save_progress
from contrast_memory_eval import digest, stream
from longmemeval import DATA_SHA
from memory_qa import units
from message_rank import rank
from span_reader import VOCAB, WEIGHTS, Span, SpanReader
from time_check import checked_pack, fingerprint
from time_trial import score
from turn_calendar import timestamp

POLICIES = ("one", "five", "margin5", "agreement")
DIRECT = re.compile(r"^\s*(?:who|what|where|which)\b", re.IGNORECASE)


def shortlist(sample):
    recs = sample["records"]
    if any(timestamp(r["date"]) > timestamp(sample["date"]) for r in recs):
        raise ValueError("Future record")
    if not recs:
        return []
    return rank(recs, sample["hits"], sample["question"], overlap_only=True)[:5]


def decide(records, order, spans, policy):
    """Only return a substring of an authorized source. Agreement needs two turns."""
    if policy not in POLICIES:
        raise ValueError("Unknown policy")
    if len(set(order)) != len(order) or any(not 0 <= i < len(records) for i in order):
        raise ValueError("Invalid shortlist")

    def text(hit):
        return records[order[hit.record]]["text"][hit.start : hit.end]

    def key(hit):
        r = records[order[hit.record]]
        return r["session"], r["turn"]

    allowed = []
    for h in spans:
        if (
            not 0 <= h.record < len(order)
            or not 0 <= h.start < h.end <= len(records[order[h.record]]["text"])
            or not math.isfinite(h.margin)
        ):
            raise ValueError("Invalid prediction")
        if policy == "one" and h.record != 0:
            continue
        if h.margin > (5 if policy == "margin5" else 0) and units(text(h)):
            allowed.append(h)
    for h in sorted(allowed, key=lambda hit: (-hit.margin, hit.record)):
        refs = [order[h.record]]
        if policy == "agreement":
            other = next(
                (
                    g
                    for g in allowed
                    if key(g) != key(h) and units(text(h)) == units(text(g))
                ),
                None,
            )
            if other is None:
                continue
            refs.append(order[other.record])
        return {
            "text": text(h),
            "indices": refs,
            "status": "answered",
            "retried": False,
        }
    return {
        "text": "",
        "indices": [],
        "status": "unknown" if records else "insufficient_history",
        "retried": False,
    }


def predict(reader, sample):
    order = shortlist(sample)
    texts = [sample["records"][i]["text"] for i in order]
    start = perf_counter()
    result = reader.spans(sample["question"], texts)
    return {
        "order": order,
        "spans": [asdict(h) for h in result],
        "seconds": perf_counter() - start,
    }


def trial(data, samples, replies):
    """Fully materialize every decision before streaming any labels."""
    decisions = []
    for sample, result in zip(samples, replies, strict=True):
        order = shortlist(sample)
        if order != result["order"]:
            raise ValueError("Changed ranking")
        hits = [Span(**r) for r in result["spans"]]
        decisions.append(
            {
                method: decide(sample["records"], order, hits, method)
                for method in POLICIES
            }
        )
    frozen = fingerprint(decisions)
    report = {
        m: {g: Counter() for g in ("eligible", "late", "missing", "direct_eligible")}
        for m in POLICIES
    }
    for row, sample, answers in zip(stream(data), samples, decisions, strict=True):
        for method, pred in answers.items():
            group, stats = score(row, sample, pred, True)
            keys = (
                "rows",
                "answered",
                "unknown",
                "insufficient_history",
                "exact",
                "exact_marked",
                "marked",
                "f1",
            )
            counts = {k: stats[k] for k in keys}
            report[method][group].update(counts)
            if group == "eligible" and DIRECT.search(sample["question"]):
                report[method]["direct_eligible"].update(counts)
    for groups in report.values():
        for c in groups.values():
            c["mean_f1"] = c.pop("f1") / max(1, c["rows"])
        if [groups[g]["rows"] for g in ("eligible", "late", "missing")] != [
            429,
            41,
            30,
        ]:
            raise ValueError("Wrong question groups")
    return {"decisions_sha256": frozen, "results": report}


def run(a):
    if digest(a.data) != DATA_SHA:
        raise ValueError("Wrong data")
    samples = checked_pack(a.pack, a.manifest)["samples"]
    who = {
        "reader": WEIGHTS,
        "vocab": VOCAB,
        "data": DATA_SHA,
        "pack": digest(a.pack),
        "mlx": mx.__version__,
        "scripts": {
            n: digest(Path(__file__).with_name(n + ".py"))
            for n in (
                "span_trial",
                "span_reader",
                "time_trial",
                "message_rank",
                "memory_qa",
            )
        },
    }
    private = a.out.with_suffix(".progress.json")
    state = (
        json.loads(private.read_bytes())
        if private.exists()
        else {"identity": who, "results": []}
    )
    replies = state["results"]
    if state["identity"] != who or len(replies) > len(samples):
        raise ValueError("Wrong checkpoint")
    reader = SpanReader(a.reader)
    mx.set_cache_limit(16 << 20)
    for sample in samples[len(replies) :]:
        replies.append(predict(reader, sample))
        if len(replies) % 10 == 0:
            save_progress(private, state)
            print(
                len(replies),
                len(samples),
                round(sum(r["seconds"] for r in replies), 2),
                flush=True,
            )
    out = trial(a.data, samples, replies)
    out.update(
        identity=who,
        median_s=median(r["seconds"] for r in replies if r["order"]),
        total_s=sum(r["seconds"] for r in replies),
        pairs=sum(len(r["order"]) for r in replies),
    )
    with a.out.open("x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reader", "data", "pack", "manifest", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        p.error("Use a fresh report path")
    run(args)
