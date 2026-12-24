"""Separate retrieval, excerpt selection, citation and answer failures after inference.

This scorer requires a completed cited-reader run. It never feeds the annotations
or the previous model's answers to a reader. Only metrics and row numbers leave it.
"""

import argparse
import json
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from unicodedata import normalize


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def source_key(item):
    s, t = item["session"], item["turn"]
    a, b = item["span"]
    if any(type(x) is not int for x in (s, t, a, b)) or min(s, t, a) < 0 or a >= b:
        raise ValueError("Invalid message reference")
    return s, t, a, b


def audit_row(row, sample, ranking, trial, baseline, size):
    negative = row["question_id"].endswith("_abs")
    if (
        any(
            r["unanswerable"] != negative or r["type"] != row["question_type"]
            for r in (ranking, trial, baseline)
        )
        or sample["question"] != row["question"]
        or sample["date"] != row["question_date"]
        or sample["archive"] != trial["archive"]
    ):
        raise ValueError("Question mismatch")
    method = ranking["methods"]["fused"]
    ids = row["haystack_session_ids"]
    hits = method["sessions"]
    if (
        len(hits) != 5
        or len(set(hits)) != 5
        or any(type(s) is not int or not 0 <= s < len(ids) for s in hits)
    ):
        raise ValueError("Expected five authorized sessions")
    records = {}
    for item in sample["records"]:
        key = source_key(item)
        s, t, _, end = key
        if (
            s not in hits
            or end > size
            or key in records
            or t >= len(row["haystack_sessions"][s])
        ):
            raise ValueError("Invalid excerpt scope")
        msg = row["haystack_sessions"][s][t]
        if (
            item["role"] != msg["role"]
            or item["date"] != row["haystack_dates"][s]
            or not item["text"]
            or item["text"] not in normalize("NFC", msg["content"])
        ):
            raise ValueError("Excerpt does not match its original message")
        records[key] = msg.get("has_answer") is True
    cited = {source_key(r) for r in trial["sources"]}
    status = trial["status"]
    if (
        len(cited) != len(trial["sources"])
        or not cited <= records.keys()
        or status not in ("answered", "invalid", "unknown")
        or bool(cited) != (status == "answered")
    ):
        raise ValueError("Citation outside the private prompt or inconsistent reply")
    if negative:
        return {
            "stage": "missing_answer",
            "status": status,
            "previous_refusal": baseline["abstained"],
        }
    need = set(row["answer_session_ids"])
    if not need:
        raise ValueError("Missing evidence annotations")
    found = need <= {ids[s] for s in hits}
    available = need <= {ids[k[0]] for k in records if records[k]}
    cited_sessions = need <= {ids[k[0]] for k in cited}
    cited_turns = need <= {ids[k[0]] for k in cited if records[k]}
    if (
        found != (method["own"] <= 5)
        or cited_sessions != trial["all_sessions"]
        or cited_turns != trial["labelled_turns"]
        or (trial["exact"] and not cited)
    ):
        raise ValueError("Independent score mismatch")
    if not found:
        stage = "missing_session"
    elif not available:
        stage = "missing_turn"
    elif not cited_turns:
        stage = "uncited_turn"
    else:
        stage = "cited_turn"
    return {
        "stage": stage,
        "status": status,
        "exact": trial["exact"],
        "previous_exact": baseline["exact"],
    }


def summarize(items):
    counts = {}
    for item in items:
        group = counts.setdefault(item["stage"], Counter())
        group["n"] += 1
        group[item["status"]] += 1
        if "exact" in item:
            x, y = item["previous_exact"], item["exact"]
            group["exact"] += y
            group["gained"] += y and not x
            group["lost"] += x and not y
        else:
            group["previous_refusal"] += item["previous_refusal"]
    return counts


def run(a):
    paths = {
        k: getattr(a, k) for k in ("data", "pack", "rankings", "trial", "baseline")
    }
    hashes = {k: digest(v) for k, v in paths.items()}
    trial = json.loads(a.trial.read_bytes())
    baseline = json.loads(a.baseline.read_bytes())
    pack = json.loads(a.pack.read_bytes())
    ranks = json.loads(a.rankings.read_bytes())
    if (
        not ranks["complete"]
        or any(
            r["dataset"] != hashes["data"]
            for r in (ranks["sha256"], trial["sha256"], baseline["sha256"], pack)
        )
        or any(
            r["rankings"] != hashes["rankings"]
            for r in (trial["sha256"], baseline["sha256"], pack)
        )
        or trial["sha256"]["pack"] != hashes["pack"]
        or trial["sha256"]["reader"] != baseline["sha256"]["reader"]
    ):
        raise ValueError("Incompatible trial, pack or baseline")
    memberships = [
        j for j, arc in enumerate(ranks["archives"]) for _ in range(arc["histories"])
    ]
    if len(memberships) != 500:
        raise ValueError("Incomplete LongMemEval-S run")
    items = []
    streams = zip(
        json.loads(a.data.read_bytes()),
        pack["samples"],
        ranks["queries"],
        trial["queries"],
        baseline["queries"],
        memberships,
        strict=True,
    )
    for i, (row, sample, rank, test, base, j) in enumerate(streams):
        if any(q["row"] != i for q in (rank, test, base)) or j != sample["archive"]:
            raise ValueError("Question order or archive differs")
        size = ranks["archives"][j]["tokens_verified"]
        if size != 4_194_304:
            raise ValueError("Unexpected archive size")
        result = audit_row(row, sample, rank, test, base, size)
        items.append({"row": i, **result})
    totals = summarize(items)
    return {"sha256": hashes, "stages": totals, "queries": items}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "pack", "rankings", "trial", "baseline", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report["stages"]))
