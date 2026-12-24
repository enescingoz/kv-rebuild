"""Reopen fixed citations and evaluate answer, evidence and missing-fact decisions."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from claim_check import decide
from contrast_memory_eval import digest
from evidence_notes import decode
from longmemeval import DATA_SHA
from memory_qa import units
from notes_twins import MODES, requests, twins
from operand_trial import Result, measure
from quantity_trial import prepare
from time_check import fingerprint


def restore(fixtures, items, baseline):
    report = json.loads(baseline.read_bytes())
    state = json.loads(baseline.with_suffix(".progress.json").read_bytes())
    key = report["inputs"]
    if (
        key != state["key"]
        or key["data"] != digest(fixtures)
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in key["scripts"].items()
        )
    ):
        raise ValueError("Changed paired trial")
    saved = state["replies"]
    jobs = sorted(requests(items))
    signature = fingerprint(
        [(k, saved[k]["reply"], saved[k]["truncated"]) for k, *_ in jobs]
    )
    if (
        report["outputs"] != signature
        or len(jobs) != report["prompts"]
        or len(saved) != len(jobs)
    ):
        raise ValueError("Incomplete or altered responses")
    replies = {}
    for k, i, absent, mode, _ in jobs:
        rows = twins(items[i])[absent]["records"]
        status, text, ids = decode(
            saved[k]["reply"], saved[k]["truncated"], rows, range(len(rows)), mode
        )
        replies[i, absent, mode] = {"status": status, "text": text, "indices": ids}
    return replies


def paired(path, baseline):
    items = json.loads(path.read_bytes())
    raw = restore(path, items, baseline) if baseline else {}
    results = {}
    for mode in MODES if baseline else ("arithmetic",):
        predictions = []
        for i, item in enumerate(items):
            pair = []
            for absent, s in enumerate(twins(item)):
                result = decide(
                    s["question"], s["date"], s["records"], raw.get((i, absent, mode))
                )
                pair.append(asdict(result) if result else None)
            predictions.append(pair)
        signature = fingerprint(predictions)
        counts = defaultdict(Counter)
        for item, (positive, negative) in zip(items, predictions, strict=True):
            c = counts[item["kind"]]
            exact = bool(positive and units(positive["text"]) == units(item["answer"]))
            sources = bool(
                exact and sorted(j + 1 for j in positive["indices"]) == item["sources"]
            )
            missing = negative is None
            c.update(
                stories=1,
                attempts=int(positive is not None),
                correct=int(exact),
                grounded=int(sources),
                withheld=int(missing),
                pairs=int(sources and missing),
            )
        results[mode] = {"decisions": signature, "counts": counts}
    return results


def quantities(path):
    if digest(path) != DATA_SHA:
        raise ValueError("Use the pinned LongMemEval-S file")
    tasks = prepare(path, False)
    predictions = {}
    for i, t in tasks.items():
        records = [
            {"date": r.timestamp, "role": "user", "text": r.text} for r in t.rows
        ]
        result = decide(t.question, t.now, records)
        if result is None:
            answer = Result("", ())
        else:
            answer = Result(
                result.text,
                tuple(t.rows[j] for j in result.indices),
                tuple(map(str, result.operands)),
            )
        predictions[i] = {"checked": answer}
    stamp = fingerprint(
        {
            i: json.dumps(asdict(x["checked"]), sort_keys=True, default=str)
            for i, x in predictions.items()
        }
    )
    return {"decisions": stamp, "counts": measure(path, False, predictions)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--fixtures", type=Path)
    choice.add_argument("--data", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or (a.data and a.baseline):
        p.error("Use a new report and a paired baseline only with paired stories")
    report = {
        "input": digest(a.data or a.fixtures),
        "baseline": digest(a.baseline) if a.baseline else None,
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "claim_check",
                "claim_audit",
                "notes_twins",
                "quantity_plan",
                "operands",
                "operand_trial",
                "quantity_trial",
                "elapsed_time",
                "contrast_memory",
            )
        },
        "results": quantities(a.data) if a.data else paired(a.fixtures, a.baseline),
    }
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["results"])
