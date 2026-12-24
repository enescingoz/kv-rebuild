"""Run paired cited-reader trials. Keep texts private and score after both passes."""

import argparse
import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from unicodedata import normalize

from bounded_citations import read
from check_seek import save_progress
from contrast_memory_eval import digest, stream
from longmemeval import DATA_SHA
from memory_qa import evaluate
from time_check import chat_id, checked_pack, fingerprint
from time_scope import visible
from turn_calendar import timestamp


def plan(a):
    pack = checked_pack(a.pack, a.manifest)
    audit = json.loads(a.audit.read_bytes())
    changes = json.loads(a.controls.read_bytes())
    if (
        audit["script"] != digest(Path(__file__).with_name("time_check.py"))
        or audit["pack"] != digest(a.pack)
        or audit["controls"] != digest(a.controls)
        or audit["reconstructed"] != len(pack["samples"])
        or audit["changed_chats"] != len(changes)
    ):
        raise ValueError("Unverified control pack")
    primary = pack["samples"]
    extra = {int(k): v for k, v in changes.items()}
    if len(extra) != len(changes) or any(
        str(i) not in changes or not 0 <= i < len(primary) for i in extra
    ):
        raise ValueError("Invalid control IDs")
    jobs = []
    for mode, items in (
        ("restricted", enumerate(primary)),
        ("control", sorted(extra.items())),
    ):
        for i, case in items:
            hits = case["hits"]
            records = case["records"]
            if (
                len(hits) > 5
                or len(set(hits)) != len(hits)
                or bool(records) != (len(hits) == 5)
                or any(type(j) is not int or j < 0 for j in hits)
                or any(r["session"] not in hits for r in records)
            ):
                raise ValueError("Invalid selected sessions")
            if mode == "restricted":
                if any(timestamp(r["date"]) > timestamp(case["date"]) for r in records):
                    raise ValueError("Later evidence")
            elif (
                case["date"] != primary[i]["date"]
                or case["question"] != primary[i]["question"]
                or chat_id(case) == chat_id(primary[i])
                or not records
            ):
                raise ValueError("Misaligned control")
            jobs.append((mode, i, case))
    return jobs


def row_hash(job):
    mode, i, case = job
    return fingerprint([mode, i, case, chat_id(case)])


def validate(job, pred):
    records = job[2]["records"]
    refs = pred["indices"]
    if (
        pred["row_hash"] != row_hash(job)
        or pred["status"]
        not in ("answered", "unknown", "invalid", "insufficient_history")
        or (pred["status"] == "insufficient_history") != (not records)
        or (pred["status"] == "answered") != bool(refs)
        or bool(pred["text"]) != bool(refs)
        or len(set(refs)) != len(refs)
        or any(type(j) is not int or not 0 <= j < len(records) for j in refs)
        or type(pred["retried"]) is not bool
        or (pred["retried"] and not records)
        or (pred["status"] == "invalid" and not pred["retried"])
    ):
        raise ValueError("Reply or checkpoint does not match the original prompt")


def predict(reader, job):
    case = job[2]
    if case["records"]:
        start = perf_counter()
        pred = read(reader, case["records"], case["date"], case["question"])
        pred.pop("sources")
        pred["seconds"] = perf_counter() - start
    else:
        pred = {
            "status": "insufficient_history",
            "retried": False,
            "text": "",
            "indices": [],
            "prompt": 0,
            "seconds": 0,
        }
    pred["row_hash"] = row_hash(job)
    validate(job, pred)
    return pred


def score(row, case, pred, restricted):
    if case["question"] != row["question"] or case["date"] != row["question_date"]:
        raise ValueError("Question mismatch")
    dates = row["haystack_dates"]
    names = row["haystack_session_ids"]
    allowed = set(visible(dates, case["date"]))
    permitted = allowed if restricted else set(range(len(dates)))
    if len(names) != len(dates) or not set(case["hits"]) <= permitted:
        raise ValueError("Out-of-scope hit")
    marked = set()
    cited_later = False
    for j in pred["indices"]:
        src = case["records"][j]
        s, t = src["session"], src["turn"]
        if s not in case["hits"] or not 0 <= t < len(row["haystack_sessions"][s]):
            raise ValueError("Invalid source")
        msg = row["haystack_sessions"][s][t]
        if (
            dates[s] != src["date"]
            or msg["role"] != src["role"]
            or not src["text"]
            or src["text"] not in normalize("NFC", msg["content"])
        ):
            raise ValueError("Mismatched source turn")
        cited_later |= s not in allowed
        if msg.get("has_answer") is True:
            marked.add(names[s])
    counts = Counter(
        rows=1,
        answered=0,
        unknown=0,
        invalid=0,
        insufficient_history=0,
        retried=int(pred["retried"]),
        cited_later=int(cited_later),
    )
    counts[pred["status"]] += 1
    if row["question_id"].endswith("_abs"):
        return "missing", counts
    required = set(row["answer_session_ids"])
    if not required or not required <= set(names):
        raise ValueError("Invalid answer label")
    group = "eligible" if required <= {names[j] for j in allowed} else "late"
    present = {names[j] for j in case["hits"]}
    shown = {
        names[r["session"]]
        for r in case["records"]
        if row["haystack_sessions"][r["session"]][r["turn"]].get("has_answer") is True
    }
    if not marked <= shown <= present:
        raise ValueError("Inconsistent evidence coverage")
    for key, reached in (
        ("all_sessions", required <= present),
        ("shown_marked", required <= shown),
        ("marked", required <= marked),
    ):
        counts[key] = int(reached)
        counts[key + "_" + pred["status"]] += int(reached)
    metric = evaluate(pred["text"], row["answer"])
    counts.update(
        exact=int(metric["exact"]),
        exact_marked=int(metric["exact"] and required <= marked),
        f1=metric["f1"],
    )
    return group, counts


def citations(case, pred):
    records = case["records"]
    return {(records[j]["session"], records[j]["turn"]) for j in pred["indices"]}


def summarize(rows, jobs, preds):
    if len(preds) != len(jobs):
        raise ValueError("Incomplete predictions")
    matched = {}
    extra = {}
    for job, pred in zip(jobs, preds, strict=True):
        validate(job, pred)
        mode, i, case = job
        target = matched if mode == "restricted" else extra
        if i in target:
            raise ValueError("Duplicate prediction")
        target[i] = (case, pred)
    totals = {
        m: {g: Counter() for g in ("eligible", "late", "missing")}
        for m in ("restricted", "all_dates")
    }
    paired = {g: Counter() for g in totals["restricted"]}
    for i, (row, key) in enumerate(zip(rows, sorted(matched), strict=True)):
        if key != i:
            raise ValueError("Missing row")
        a, b = matched[i], extra.get(i, matched[i])
        group, x = score(row, *a, True)
        _, y = score(row, *b, False)
        totals["restricted"][group].update(x)
        totals["all_dates"][group].update(y)
        if i in extra:
            fields = {
                "eligible": ("exact", "exact_marked"),
                "missing": ("unknown", "answered"),
                "late": ("answered", "unknown"),
            }[group]
            for field in fields:
                paired[group][field + "_only_restricted"] += int(x[field] > y[field])
                paired[group][field + "_only_all_dates"] += int(x[field] < y[field])
            paired[group].update(
                changed_prompts=1,
                two_prompts=int(bool(a[0]["records"])),
                control_shows_later=int(
                    any(
                        timestamp(r["date"]) > timestamp(b[0]["date"])
                        for r in b[0]["records"]
                    )
                ),
                changed_replies=int(
                    (a[1]["status"], a[1]["text"]) != (b[1]["status"], b[1]["text"])
                ),
                changed_citation_turns=int(citations(*a) != citations(*b)),
            )
    if not extra.keys() <= matched.keys():
        raise ValueError("Unmatched control")
    for groups in totals.values():
        for c in groups.values():
            if "f1" in c:
                c["mean_f1"] = c.pop("f1") / c["rows"]
    return {"results": totals, "paired": paired}


def run(a):
    import mlx.core as mx
    from mlx_lm import load

    jobs = plan(a)
    weights = {
        p.name: digest(p)
        for p in sorted(a.reader.iterdir())
        if p.suffix in {".json", ".jinja", ".safetensors", ".txt"}
    }
    if "model.safetensors" not in weights:
        raise ValueError("Expected a local MLX reader")
    identity = {
        "reader": weights,
        "runtime": {
            k: version(k) for k in ("mlx", "mlx-lm", "tokenizers", "transformers")
        },
        "dataset": DATA_SHA,
        "pack": digest(a.pack),
        "controls": digest(a.controls),
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "time_trial",
                "time_check",
                "bounded_citations",
                "memory_qa",
                "cited_reader",
            )
        },
    }
    private = a.out.with_suffix(".progress.json")
    state = {"identity": identity, "predictions": [], "peak_mlx_bytes": 0}
    if private.exists():
        state = json.loads(private.read_bytes())
    preds = state["predictions"]
    if state["identity"] != identity or len(preds) > len(jobs):
        raise ValueError("Checkpoint settings changed")
    for job, pred in zip(jobs, preds):
        validate(job, pred)
    if len(preds) < len(jobs):
        mx.set_cache_limit(32 << 20)
        reader = load(str(a.reader))
        for job in jobs[len(preds) :]:
            preds.append(predict(reader, job))
            if len(preds) % 5 == 0 or len(preds) == len(jobs):
                state["peak_mlx_bytes"] = max(
                    state["peak_mlx_bytes"], mx.get_peak_memory()
                )
                save_progress(private, state)
                print(
                    len(preds),
                    len(jobs),
                    round(sum(p["seconds"] for p in preds), 2),
                    flush=True,
                )
        del reader
        mx.clear_cache()
    if digest(a.data) != DATA_SHA:
        raise ValueError("Wrong scoring dataset")
    report = summarize(stream(a.data), jobs, preds)
    if [
        report["results"]["restricted"][g]["rows"]
        for g in ("eligible", "late", "missing")
    ] != [429, 41, 30]:
        raise ValueError("Expected all three groups")
    times = [p["seconds"] for p in preds if p["status"] != "insufficient_history"]
    report.update(
        sha256=identity,
        peak_mlx_bytes=state["peak_mlx_bytes"],
        reader_jobs=len(times),
        model_generations=len(times) + sum(p["retried"] for p in preds),
        median_reader_s=median(times),
        total_reader_s=sum(times),
    )
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["results"])


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "pack", "manifest", "audit", "controls", "reader", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir() or a.out.suffix != ".json":
        p.error("Use a new JSON report path")
    run(a)
