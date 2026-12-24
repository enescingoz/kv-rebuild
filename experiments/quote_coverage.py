"""Diagnostic after retrieval. Never give annotated answers to the reader."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from unicodedata import normalize

from contrast_memory_eval import digest, stream
from longmemeval import DATA_SHA
from memory_qa import units
from span_trial import shortlist
from time_check import checked_pack
from time_scope import visible


def contains(text, phrase):
    """Casefolded, whole normalized units. Never concatenate across turns."""
    words = units(normalize("NFC", text))
    if not phrase:
        raise ValueError("Empty answer")
    return any(
        w == phrase[0] and words[i : i + len(phrase)] == phrase
        for i, w in enumerate(words)
    )


def coverage(row, case):
    if case["question"] != row["question"] or case["date"] != row["question_date"]:
        raise ValueError("Different case")
    choices = shortlist(case)
    allowed = visible(row["haystack_dates"], case["date"])
    if not set(case["hits"]) <= set(allowed):
        raise ValueError("Out of scope")
    names = row["haystack_session_ids"]
    required = set(row["answer_session_ids"])
    if row["question_id"].endswith("_abs"):
        return "missing", {"rows": 1}
    if not required or not required <= {names[i] for i in allowed}:
        return "late", {"rows": 1}
    phrase = units(row["answer"])
    records = case["records"]
    any_turn = any_marked = any_user = False
    for i in allowed:
        for m in row["haystack_sessions"][i]:
            if contains(m["content"], phrase):
                any_turn = True
                any_marked |= m.get("has_answer") is True and names[i] in required
                any_user |= m["role"] == "user"
    marked = set()
    matched = set()
    for i, r in enumerate(records):
        if r["session"] not in case["hits"]:
            raise ValueError("Unranked source")
        msg = row["haystack_sessions"][r["session"]][r["turn"]]
        if r["text"] not in normalize("NFC", msg["content"]):
            raise ValueError("Mismatched excerpt")
        if contains(r["text"], phrase):
            matched.add(i)
            if msg.get("has_answer") is True and names[r["session"]] in required:
                marked.add(i)
    return "eligible", {
        "rows": 1,
        "history": int(any_turn),
        "user": int(any_user),
        "marked_history": int(any_marked),
        "pack": int(bool(matched)),
        "marked_pack": int(bool(marked)),
        "top5": int(bool(matched.intersection(choices))),
        "marked_top5": int(bool(marked.intersection(choices))),
    }


def run(args):
    begin = perf_counter()
    if digest(args.data) != DATA_SHA:
        raise ValueError("Different corpus")
    base = checked_pack(args.pack, args.manifest)
    groups = defaultdict(Counter)
    categories = defaultdict(Counter)
    for i, (row, case) in enumerate(
        zip(stream(args.data), base["samples"], strict=True)
    ):
        group, item = coverage(row, case)
        groups[group].update(item)
        if group == "eligible":
            categories[row["question_type"]].update(item)
        if (i + 1) % 100 == 0:
            print(i + 1, round(perf_counter() - begin, 2), flush=True)
    if [groups[g]["rows"] for g in ("eligible", "late", "missing")] != [429, 41, 30]:
        raise ValueError("Incomplete evaluation")
    return {
        "groups": groups,
        "categories": categories,
        "seconds": perf_counter() - begin,
        "dataset": DATA_SHA,
        "pack": digest(args.pack),
        "code": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "quote_coverage",
                "memory_qa",
                "span_trial",
                "time_scope",
                "time_pack",
            )
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pack", "manifest", "data", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh report")
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["groups"])
