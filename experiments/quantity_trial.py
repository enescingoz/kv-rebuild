"""Paired trials for direct and executable answers under the same source budget."""

import argparse
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

from check_seek import save_progress
from contrast_memory_eval import digest, stream
from longmemeval import DATA_SHA
from operand_trial import FIXTURES, cases, measure, screen
from quantity_plan import MODES, Task, amounts, parse
from quoted_reports import PIN
from time_check import fingerprint
from time_scope import visible
from turn_calendar import timestamp

MAX = 64


def prepare(data, synthetic):
    tasks = {}
    for i, q, now, turns in cases(data, synthetic):
        task = Task.select(turns, q, now)
        original = {(t.session, t.turn): t for t in turns}
        for c in task.rows:
            t = original[c.session, c.turn]
            if (
                t.role != "user"
                or t.date != c.timestamp
                or timestamp(t.date) > timestamp(now)
                or c.start < 0
                or t.text[c.start : c.start + len(c.text)] != c.text
            ):
                raise ValueError("Ineligible or unverified source")
        tasks[i] = task
    if len(tasks) != (48 if synthetic else 163):
        raise ValueError("Unexpected question count")
    return tasks


def group(r, synthetic):
    if synthetic:
        return r["category"] + ("_missing" if r["answer"] is None else "_eligible")
    kind = screen(r["question"])
    if r["question_id"].endswith("_abs"):
        return kind + "_missing"
    names = r["haystack_session_ids"]
    visible_names = {names[j] for j in visible(r["haystack_dates"], r["question_date"])}
    return kind + (
        "_eligible" if set(r["answer_session_ids"]) <= visible_names else "_late"
    )


def audit(data, synthetic, tasks, statuses=None):
    result = defaultdict(Counter)
    labels = json.loads(data.read_bytes()) if synthetic else stream(data)
    for i, r in enumerate(labels):
        if i not in tasks:
            continue
        t = tasks[i]
        key = group(r, synthetic)
        ctr = result[key]
        ctr.update(questions=1, statements=len(t.rows), empty=int(not t.rows))
        if not key.endswith("_missing"):
            if synthetic:
                needed = set(r["support"])

                def source(c):
                    return c.session
            else:
                needed = set(r["answer_session_ids"])

                def source(c, item=r):
                    if item["haystack_sessions"][c.session][c.turn].get("has_answer"):
                        return item["haystack_session_ids"][c.session]
                    return None

            for name, active in (
                ("all_marked", t.rows),
                ("all_dated", [c for c in t.rows if c.day]),
                ("all_quantified", [c for c in t.rows if amounts(c.text)]),
            ):
                ctr[name] += int(bool(needed) and needed <= {source(c) for c in active})
        if statuses is not None:
            for m, s in statuses[i].items():
                ctr[m + "_" + s] += 1
    return result


def complete(reader, chat):
    from mlx_lm import stream_generate

    model, tokenizer = reader
    ids = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
    if len(ids) + MAX > 8192:
        raise ValueError("Check evidence budget")
    reply = ""
    finish = None
    before = perf_counter()
    for step in stream_generate(model, tokenizer, prompt=ids, max_tokens=MAX):
        reply += step.text
        finish = step.finish_reason
    return {
        "reply": reply if finish == "stop" else "",
        "seconds": perf_counter() - before,
        "tokens": len(ids),
    }


def run(a):
    started = perf_counter()
    data = a.data or a.fixtures
    synthetic = a.data is None
    if not synthetic and digest(data) != DATA_SHA:
        raise ValueError("Unknown corpus")
    tasks = prepare(data, synthetic)
    key = {
        "data": digest(data),
        "synthetic": synthetic,
        "tasks": fingerprint([(i, str(asdict(t))) for i, t in tasks.items()]),
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "quantity_trial",
                "quantity_plan",
                "operand_trial",
                "operands",
                "time_scope",
            )
        },
    }
    if a.audit:
        return {
            "inputs": key,
            "coverage": audit(data, synthetic, tasks),
            "seconds": perf_counter() - started,
        }
    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(24 << 20)
    weights = {
        p.name: digest(p)
        for p in sorted(a.model.iterdir())
        if p.suffix in (".json", ".jinja", ".safetensors")
    }
    if weights != json.loads(PIN.read_bytes())["sha256"]["reader"]:
        raise ValueError("Expected the pinned Qwen3 reader")
    key.update(
        model=weights,
        runtime={
            k: version(k) for k in ("mlx", "mlx-lm", "transformers", "tokenizers")
        },
    )
    progress = a.out.with_suffix(".progress.json")
    state = (
        json.loads(progress.read_bytes())
        if progress.exists()
        else {"inputs": key, "rows": {}}
    )
    if state["inputs"] != key:
        raise ValueError("Changed checkpoint")
    prior = len(state["rows"])
    reader = None
    results = {}
    statuses = {}
    times = defaultdict(list)
    for j, (i, t) in enumerate(tasks.items()):
        results[i] = {}
        statuses[i] = {}
        for mode in MODES if j % 2 == 0 else MODES[::-1]:
            request = t.chat(mode)
            k = fingerprint([i, mode, request])
            if k not in state["rows"]:
                if t.rows:
                    if reader is None:
                        reader = load(str(a.model))
                    state["rows"][k] = complete(reader, request)
                else:
                    state["rows"][k] = {"reply": "[]", "seconds": 0.0, "tokens": 0}
                save_progress(progress, state)
            s = state["rows"][k]
            statuses[i][mode], results[i][mode] = parse(t, s["reply"], mode)
            if t.rows:
                times[mode].append(s["seconds"])
        if (j + 1) % 2 == 0:
            print(j + 1, len(tasks), round(perf_counter() - started, 2), flush=True)
    del reader
    mx.clear_cache()
    frozen = fingerprint(
        [
            (i, str(asdict(x["direct"])), str(asdict(x["plan"])))
            for i, x in results.items()
        ]
    )
    if digest(data) != key["data"] or len(state["rows"]) != len(tasks) * 2:
        raise ValueError("Changed dataset or reply count")
    outcomes = audit(data, synthetic, tasks, statuses)
    scores = measure(data, synthetic, results)
    for name, methods in scores.items():
        for mode, cnt in methods.items():
            if cnt["attempts"] != outcomes[name][mode + "_answered"]:
                raise ValueError("Inconsistent attempts")
            cnt["invalid"] = outcomes[name][mode + "_invalid"]
            if name.endswith("_missing"):
                cnt["refusals"] = outcomes[name][mode + "_declined"]
    return {
        "inputs": key,
        "answers": frozen,
        "prior": prior,
        "outcomes": outcomes,
        "scores": scores,
        "median_s": {m: median(v) for m, v in times.items()},
        "last_process_s": perf_counter() - started,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    group_flags = cli.add_mutually_exclusive_group()
    group_flags.add_argument("--data", type=Path)
    group_flags.add_argument("--fixtures", type=Path, default=FIXTURES)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--audit", action="store_true")
    args = cli.parse_args()
    if args.out.exists() or not (args.model or args.audit):
        cli.error("Use an unused path and either --model or --audit")
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
