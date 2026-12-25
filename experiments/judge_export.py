"""Write private LongMemEval hypotheses for a separate judge. No network calls."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from contrast_memory_eval import digest, stream
from longmemeval import DATA_SHA
from time_trial import plan, summarize


def hypotheses(rows, jobs, predictions, mode):
    if mode not in ("restricted", "all_dates"):
        raise ValueError("Expected one cutoff policy")
    base, changed = {}, {}
    for (scope, i, case), pred in zip(jobs, predictions, strict=True):
        selected = base if scope == "restricted" else changed
        if scope not in {"restricted", "control"} or i in selected:
            raise ValueError("Duplicate or unknown row")
        selected[i] = (case, pred)
    if not changed.keys() <= base.keys():
        raise ValueError("Unpaired control")
    if mode == "all_dates":
        base.update(changed)
    counts = Counter()
    result = []
    seen = set()
    for i, row in enumerate(rows):
        case, pred = base.pop(i)
        key = row["question_id"]
        if (
            key in seen
            or case["question"] != row["question"]
            or case["date"] != row["question_date"]
        ):
            raise ValueError("Duplicate ID or misaligned row")
        seen.add(key)
        state = pred["status"]
        # Only an explicit refusal is rendered as Unknown. No imputation for parser failures.
        text = {
            "answered": pred["text"],
            "unknown": "Unknown",
            "invalid": "",
            "insufficient_history": "",
        }[state]
        counts[state] += 1
        result.append({"question_id": key, "hypothesis": text})
    if base:
        raise ValueError("Unused predictions")
    return result, counts


def export(a):
    trial = json.loads(a.trial.read_bytes())
    state = json.loads(a.progress.read_bytes())
    settings = trial["sha256"]
    if (
        state["identity"] != settings
        or DATA_SHA != settings["dataset"]
        or digest(a.data) != DATA_SHA
        or digest(a.pack) != settings["pack"]
        or digest(a.controls) != settings["controls"]
    ):
        raise ValueError("Wrong inputs")
    jobs = plan(a)
    predictions = state["predictions"]
    computed = summarize(stream(a.data), jobs, predictions)
    if any(trial[k] != v for k, v in computed.items()):
        raise ValueError("Saved scoring differs")
    records, counts = hypotheses(stream(a.data), jobs, predictions, a.mode)
    if len(records) != 500 or a.out.suffix != ".jsonl":
        raise ValueError("Use a complete sample and a private JSONL file")
    with a.out.open("x", encoding="utf8") as f:
        for item in records:
            print(json.dumps(item, ensure_ascii=False), file=f)
    print(a.mode, len(records), dict(counts))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for field in (
        "data",
        "pack",
        "manifest",
        "controls",
        "audit",
        "trial",
        "progress",
        "out",
    ):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--mode", choices=("restricted", "all_dates"), required=True)
    export(p.parse_args())
