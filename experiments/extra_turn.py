"""Paired test of one extra user message on multi-session questions."""

import argparse
import json
import os
from collections import Counter
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from statistics import median
from unicodedata import normalize

from check_seek import save_progress
from contrast_memory_eval import digest, stream
from marked_turns import add, prepare
from memory_qa import units
from time_check import fingerprint
from time_trial import predict, row_hash, score, validate


def choose(row, clean, original):
    """Find the largest shared-word gap in the same session and insertion slot."""
    required = [(r["session"], r["turn"], r["text"]) for r in clean["records"]]
    marked = set(required)
    records = original["records"]
    if [
        (r["session"], r["turn"], r["text"])
        for r in records
        if (r["session"], r["turn"], r["text"]) in marked
    ] != required:
        return None
    words = set(units(clean["question"]))
    options = []
    slot = 0
    for i, r in enumerate(records):
        s, t = r["session"], r["turn"]
        msg = row["haystack_sessions"][s][t]
        if (s, t, r["text"]) in marked:
            slot += 1
        elif r["role"] == "user" and msg.get("has_answer") is not True:
            if (
                msg["role"] != "user"
                or not r["text"]
                or r["text"] not in normalize("NFC", msg["content"])
                or r["date"] != row["haystack_dates"][s]
            ):
                raise ValueError("Changed excerpt")
            options.append((slot, s, len(set(units(r["text"])) & words), i))
    best = None
    for a, b in combinations(options, 2):
        if a[:2] != b[:2] or a[2] == b[2]:
            continue
        low, high = sorted([a, b], key=lambda x: x[2])
        x, y = (len(records[v[3]]["text"]) for v in (low, high))
        if 5 * min(x, y) < 4 * max(x, y):
            continue
        gap = high[2] - low[2]
        if best is None or gap > best[0]:
            best = gap, low, high
    if best is None:
        raise ValueError("No matched pair")
    cases = []
    for slot, s, count, i in best[1:]:
        items = clean["records"].copy()
        items.insert(slot, records[i])
        cases.append(
            (
                dict(
                    clean,
                    records=items,
                    hits=list(dict.fromkeys(m["session"] for m in items)),
                ),
                slot,
                count,
            )
        )
    return cases


def reply_hash(preds):
    return fingerprint([{k: v for k, v in p.items() if k != "seconds"} for p in preds])


def prepare_pairs(a):
    info, targets, jobs, primary, settings = prepare(a)
    oracle = json.loads(a.marked.read_bytes())
    report = json.loads(a.report.read_bytes())
    replies = oracle["replies"]
    if (
        info != oracle["inputs"]
        or info != report["inputs"]
        or reply_hash(replies) != report["output"]
    ):
        raise ValueError("Different clean prompts or responses")
    clean = {}
    for job, pred in zip(targets, replies, strict=True):
        validate(job, pred)
        clean[job[1]] = job[2], pred
    pairs = []
    tests = []
    metrics = Counter()
    for i, row in enumerate(stream(a.data)):
        if i not in clean or row["question_type"] != "multi-session":
            continue
        case, answer = clean[i]
        orig = jobs[i][2]
        pair = choose(row, case, orig)
        if pair is None:
            continue
        before = score(row, orig, primary[i], True)[1]
        after = score(row, case, answer, True)[1]
        metrics.update(
            original=before["exact"],
            clean=after["exact"],
            gained=int(after["exact"] > before["exact"]),
            lost=int(after["exact"] < before["exact"]),
        )
        pairs.append((i, case, answer, pair))
        for label, (extra, _, _) in zip(("low", "high"), pair, strict=True):
            tests.append((label, i, extra))
    if len(pairs) != 88:
        raise ValueError("Unexpected matched sample")
    cfg = {
        "reference": digest(a.report),
        "script": digest(Path(__file__)),
        "prompts": fingerprint([row_hash(job) for job in tests]),
        "questions": len(pairs),
        "baseline": dict(metrics),
    }
    return cfg, pairs, tests, settings


def summarize(data, pairs, replies):
    totals = {k: Counter() for k in ("clean", "low", "high")}
    by_id = {
        i: (case, answer, pair, replies[j * 2 : j * 2 + 2])
        for j, (i, case, answer, pair) in enumerate(pairs)
    }
    for i, row in enumerate(stream(data)):
        if i not in by_id:
            continue
        case, answer, pair, results = by_id.pop(i)
        base = score(row, case, answer, True)[1]
        add(totals["clean"], base)
        prev = base
        for key, (case, slot, count), pred in zip(
            ("low", "high"), pair, results, strict=True
        ):
            group, stats = score(row, case, pred, True)
            if group != "eligible" or not stats["shown_marked"]:
                raise ValueError("Changed evidence coverage")
            c = totals[key]
            add(c, stats)
            c.update(
                cited_extra=int(slot in pred["indices"]),
                overlap=count,
                chars=len(case["records"][slot]["text"]),
                gained=int(stats["exact"] > base["exact"]),
                lost=int(stats["exact"] < base["exact"]),
                gained_vs_previous=int(stats["exact"] > prev["exact"]),
                lost_vs_previous=int(stats["exact"] < prev["exact"]),
            )
            prev = stats
    if by_id:
        raise ValueError("Incomplete dataset")
    return totals


def run(a):
    key, pairs, tests, settings = prepare_pairs(a)
    if a.preflight:
        return key
    if not a.reader or json.loads(a.frozen.read_bytes()) != key:
        raise ValueError("Use the frozen paired prompts")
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
        raise ValueError("Different reader")
    private = a.out.with_suffix(".progress.json")
    state = (
        json.loads(private.read_bytes())
        if private.exists()
        else {"inputs": key, "replies": [], "peak_mlx_bytes": 0}
    )
    saved = state["replies"]
    if state["inputs"] != key or len(saved) > len(tests):
        raise ValueError("Different trial")
    for j, p in zip(tests[: len(saved)], saved, strict=True):
        validate(j, p)
    if len(saved) < len(tests):
        mx.set_cache_limit(32 << 20)
        reader = load(str(a.reader))
        for j in tests[len(saved) :]:
            saved.append(predict(reader, j))
            if len(saved) % 8 == 0:
                state["peak_mlx_bytes"] = max(
                    state["peak_mlx_bytes"], mx.get_peak_memory()
                )
                save_progress(private, state)
                print(len(saved), len(tests), flush=True)
        del reader
        mx.clear_cache()
    if digest(a.data) != settings["dataset"]:
        raise ValueError("Changed dataset")
    return {
        "inputs": key,
        "output": reply_hash(saved),
        "peak_mlx_bytes": state["peak_mlx_bytes"],
        "median_s": median(p["seconds"] for p in saved),
        "results": summarize(a.data, pairs, saved),
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "data",
        "pack",
        "manifest",
        "controls",
        "audit",
        "trial",
        "progress",
        "report",
        "marked",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--reader", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--frozen", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result)
