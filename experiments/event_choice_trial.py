"""Paired private trial of date selection with two evidence orders."""

import argparse
import json
import os
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx

from check_seek import save_progress
from contrast_memory_eval import digest
from elapsed_time import UNITS
from event_choice import EMPTY, POLICIES, decide, events_for, resolve
from longmemeval import DATA_SHA
from operand_trial import FIXTURES, Result, measure
from operands import Similarity, execute
from quantity_trial import audit, prepare
from quoted_reports import PIN
from time_check import fingerprint


def lexical(task):
    x = execute(task.question, task.now, task.rows, Similarity())
    return Result(str(x.number), x.sources, x.values) if x else EMPTY


def outcomes(tasks, state):
    results = {}
    counts = Counter()
    for i, task in tasks.items():
        pred = state[str(i)]["choices"]
        results[i] = {"lexical": lexical(task)}
        for name in POLICIES:
            results[i][name] = resolve(task, pred, name)
        if pred is None:
            continue
        a = [r["index"] for r in pred["first"]]
        b = [r["index"] for r in pred["reverse"]]
        counts.update(
            asked=1,
            events=len(a),
            same_sources=int(a == b),
            same_complete=int(a == b and None not in a),
            changed_answer=int(
                results[i]["first"].answer != results[i]["reverse"].answer
            ),
            outside=sum(int(r["outside"]) for r in pred["first"] + pred["reverse"]),
            ties=sum(int(r["tied"]) for r in pred["first"] + pred["reverse"]),
            checked=sum(r is not None for r in pred["checks"]),
            non_binary=sum(r["outside"] for r in pred["checks"] if r),
        )
    return results, counts


def run(a):
    synthetic = a.data is None
    data = FIXTURES if synthetic else a.data
    if not synthetic and digest(data) != DATA_SHA:
        raise ValueError("Use the pinned dataset")
    tasks = {
        i: t for i, t in prepare(data, synthetic).items() if UNITS.match(t.question)
    }
    if len(tasks) != (16 if synthetic else 65):
        raise ValueError("Unexpected duration subset")
    key = {
        "data": digest(data),
        "synthetic": synthetic,
        "tasks": fingerprint([(i, str(asdict(t))) for i, t in tasks.items()]),
        "scripts": {
            name: digest(Path(__file__).with_name(name + ".py"))
            for name in (
                "event_choice",
                "event_choice_trial",
                "operand_trial",
                "operands",
                "quantity_trial",
                "quantity_plan",
                "elapsed_time",
                "turn_calendar",
                "evidence_probe",
                "duration_score",
                "time_scope",
            )
        },
    }
    active = {i: t for i, t in tasks.items() if events_for(t)}
    if a.preflight:
        return {
            "inputs": key,
            "questions": len(tasks),
            "selectable": len(active),
            "endpoints": sum(len(events_for(t)) for t in active.values()),
            "coverage": audit(data, synthetic, active),
        }
    from mlx_lm import load

    weights = {
        p.name: digest(p)
        for p in sorted(a.reader.iterdir())
        if p.suffix in (".json", ".jinja", ".safetensors")
    }
    if weights != json.loads(PIN.read_bytes())["sha256"]["reader"]:
        raise ValueError("Wrong reader")
    key.update(
        reader=weights,
        runtime={
            k: version(k) for k in ("mlx", "mlx-lm", "transformers", "tokenizers")
        },
    )
    path = a.out.with_suffix(".progress.json")
    state = (
        json.loads(path.read_bytes())
        if path.exists()
        else {"inputs": key, "rows": {}, "peak_mlx_bytes": 0}
    )
    rows = state["rows"]
    if state["inputs"] != key or not set(rows) <= set(map(str, tasks)):
        raise ValueError("Different checkpoint")
    prior = len(rows)
    mx.set_cache_limit(16 << 20)
    reader = load(str(a.reader))
    for i, task in tasks.items():
        if str(i) in rows:
            continue
        start = perf_counter()
        choices = decide(reader, task)
        rows[str(i)] = {"choices": choices, "seconds": perf_counter() - start}
        state["peak_mlx_bytes"] = max(state["peak_mlx_bytes"], mx.get_peak_memory())
        save_progress(path, state)
        print(len(rows), len(tasks), flush=True)
    del reader
    mx.clear_cache()
    results, counts = outcomes(tasks, rows)
    if digest(data) != key["data"]:
        raise ValueError("Data changed")
    frozen = fingerprint([(i, rows[str(i)]["choices"]) for i in tasks])
    return {
        "inputs": key,
        "output_sha256": frozen,
        "prior": prior,
        "orders": counts,
        "scores": measure(data, synthetic, results),
        "median_s": median(rows[str(i)]["seconds"] for i in active),
        "peak_mlx_bytes": state["peak_mlx_bytes"],
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path)
    source.add_argument("--synthetic", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reader", type=Path)
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    if args.out.exists() or (not args.reader and not args.preflight):
        p.error("Use a fresh output and provide the reader for inference")
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
