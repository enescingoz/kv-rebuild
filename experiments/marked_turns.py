"""Isolate reading from retrieval by handing the reader the annotated turns."""

import argparse
import json
import os
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import median
from unicodedata import normalize

from check_seek import save_progress
from contrast_memory_eval import digest, stream
from longmemeval import DATA_SHA
from time_check import fingerprint
from time_scope import visible
from time_trial import plan, predict, row_hash, score, summarize, validate
from turn_calendar import timestamp


def marked_case(row):
    """Privileged selection. No answer, gold IDs, categories or labels enter the prompt."""
    if row["question_id"].endswith("_abs"):
        return "missing", None
    dates, names = row["haystack_dates"], row["haystack_session_ids"]
    need = set(row["answer_session_ids"])
    if not need or any(names.count(n) != 1 for n in need):
        raise ValueError("Invalid session annotations")
    when = row["question_date"]
    ids = [s for s in visible(dates, when) if names[s] in need]
    if len(ids) < len(need):
        return "late", None
    ids.sort(key=lambda i: (timestamp(dates[i]), i))
    records = []
    for s in ids:
        selected = []
        for t, m in enumerate(row["haystack_sessions"][s]):
            if m.get("has_answer") is not True:
                continue
            if m["role"] not in ("user", "assistant") or not m["content"].strip():
                raise ValueError("Invalid marked message")
            selected.append(
                {
                    "session": s,
                    "turn": t,
                    "role": m["role"],
                    "date": dates[s],
                    "text": normalize("NFC", m["content"]),
                }
            )
        if not selected:
            return "incomplete", None
        records.extend(selected)
    return "complete", {
        "question": row["question"],
        "date": when,
        "hits": ids,
        "records": records,
    }


def add(c, stats):
    for field in (
        "rows",
        "answered",
        "unknown",
        "invalid",
        "shown_marked",
        "marked",
        "exact",
        "exact_marked",
        "f1",
    ):
        c[field] += stats[field]


def prepare(a):
    trial = json.loads(a.trial.read_bytes())
    original = json.loads(a.progress.read_bytes())
    settings = trial["sha256"]
    if (
        settings != original["identity"]
        or settings["dataset"] != DATA_SHA
        or digest(a.data) != DATA_SHA
        or digest(a.pack) != settings["pack"]
        or digest(a.controls) != settings["controls"]
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in settings["scripts"].items()
        )
    ):
        raise ValueError("Mismatched baseline")
    jobs = plan(a)
    predictions = original["predictions"]
    base = summarize(stream(a.data), jobs, predictions)
    if any(trial[k] != v for k, v in base.items()):
        raise ValueError("Original results do not reproduce")
    groups = Counter()
    incomplete = Counter()
    reference = defaultdict(Counter)
    targets = []
    for i, row in enumerate(stream(a.data)):
        mode, index, case = jobs[i]
        if mode != "restricted" or index != i:
            raise ValueError("Wrong order")
        status, control = marked_case(row)
        group, metrics = score(row, case, predictions[i], True)
        groups[status] += 1
        if group != "eligible":
            if group != status:
                raise ValueError("Different cutoff")
            continue
        if status == "incomplete":
            incomplete[row["question_type"]] += 1
            if metrics["shown_marked"] or metrics["marked"]:
                raise ValueError("Unexpected evidence")
        elif status == "complete":
            targets.append(("marked", i, control))
        else:
            raise ValueError("Ineligible question")
        add(reference[status], metrics)
    if groups != {"complete": 402, "incomplete": 27, "late": 41, "missing": 30}:
        raise ValueError("Unexpected sample")
    key = {
        "trial": digest(a.trial),
        "dataset": DATA_SHA,
        "script": digest(Path(__file__)),
        "original_predictions": fingerprint(predictions),
        "prompts": fingerprint([row_hash(job) for job in targets]),
        "groups": groups,
        "incomplete_types": incomplete,
        "reference": dict(reference),
        "marked_turns": sum(len(job[2]["records"]) for job in targets),
    }
    return key, targets, jobs, predictions, settings


def compare(rows, targets, replies, jobs, predictions):
    by_id = {}
    for job, pred in zip(targets, replies, strict=True):
        validate(job, pred)
        by_id[job[1]] = (job[2], pred)
    if len(by_id) != len(targets):
        raise ValueError("Duplicate target")
    totals = defaultdict(Counter)
    for i, row in enumerate(rows):
        if i not in by_id:
            continue
        control, reply = by_id.pop(i)
        group, old = score(row, jobs[i][2], predictions[i], True)
        new_group, new = score(row, control, reply, True)
        if group != "eligible" or new_group != group or not new["shown_marked"]:
            raise ValueError("Incomplete control")
        for k in (
            "total",
            "shown" if old["shown_marked"] else "missed",
            row["question_type"],
        ):
            c = totals[k]
            add(c, new)
            for metric in ("exact", "exact_marked"):
                c["original_" + metric] += old[metric]
                c[metric + "_gained"] += new[metric] > old[metric]
                c[metric + "_lost"] += new[metric] < old[metric]
    if by_id:
        raise ValueError("Incomplete dataset")
    return dict(totals)


def run(a):
    key, targets, jobs, predictions, settings = prepare(a)
    if a.preflight:
        return key
    if not a.reader or json.loads(a.frozen.read_bytes()) != key:
        raise ValueError("Use the frozen prompts and local reader")
    import mlx.core as mx
    from mlx_lm import load

    weights = {
        p.name: digest(p)
        for p in sorted(a.reader.iterdir())
        if p.suffix in {".json", ".jinja", ".safetensors", ".txt"}
    }
    if weights != settings["reader"] or any(
        version(k) != v for k, v in settings["runtime"].items()
    ):
        raise ValueError("Reader or libraries differ from baseline")
    private = a.out.with_suffix(".progress.json")
    state = {"inputs": key, "replies": [], "peak_mlx_bytes": 0}
    if private.exists():
        state = json.loads(private.read_bytes())
    saved = state["replies"]
    if state["inputs"] != key or len(saved) > len(targets):
        raise ValueError("Different run")
    for j, pred in zip(targets, saved):
        validate(j, pred)
    if len(saved) < len(targets):
        mx.set_cache_limit(32 << 20)
        reader = load(str(a.reader))
        for job in targets[len(saved) :]:
            saved.append(predict(reader, job))
            if len(saved) % 5 == 0 or len(saved) == len(targets):
                state["peak_mlx_bytes"] = max(
                    state["peak_mlx_bytes"], mx.get_peak_memory()
                )
                save_progress(private, state)
                print(len(saved), len(targets), flush=True)
        del reader
        mx.clear_cache()
    if digest(a.data) != DATA_SHA:
        raise ValueError("Changed dataset")
    return {
        "inputs": key,
        "frozen": digest(a.frozen),
        "output": fingerprint(
            [{k: v for k, v in p.items() if k != "seconds"} for p in saved]
        ),
        "peak_mlx_bytes": state["peak_mlx_bytes"],
        "median_s": median(p["seconds"] for p in saved),
        "results": compare(stream(a.data), targets, saved, jobs, predictions),
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "data",
        "pack",
        "manifest",
        "controls",
        "audit",
        "trial",
        "progress",
        "out",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--reader", type=Path)
    select = p.add_mutually_exclusive_group(required=True)
    select.add_argument("--preflight", action="store_true")
    select.add_argument("--frozen", type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Fresh output required")
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result.get("groups") or result["results"]["total"])
