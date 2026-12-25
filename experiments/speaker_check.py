"""Replay frozen LoCoMo replies with speaker and explicit-negative checks."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from unicodedata import normalize

from absence_check import checked
from conversation_transfer import DATA, sample, score
from dense_reference import digest
from memory_qa import evaluate
from time_check import fingerprint


def mentions(text, name):
    if not name.strip():
        raise ValueError("Empty name")
    return bool(
        re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.IGNORECASE)
    )


def wrong_speaker(question, people, citations):
    """Use only trusted speaker tags or explicit names. No pronoun resolution."""
    if len(people) != 2 or len({n.casefold() for n in people}) != 2:
        raise ValueError("Need two distinct speakers")
    if not citations or any(turn["speaker"] not in people for turn in citations):
        raise ValueError("Missing or foreign speaker")
    named = [n for n in people if mentions(question, n)]
    if len(named) != 1:
        return False
    name = named[0]
    return not any(
        turn["speaker"] == name or mentions(turn["text"], name) for turn in citations
    )


def screen(question, people, citations, text):
    if not text or not citations:
        raise ValueError("A positive answer must have text and sources")
    matching = [t for t in citations if not wrong_speaker(question, people, [t])]
    reply = {
        "status": "answered",
        "text": text,
        "sources": [
            {"role": "user", "text": normalize("NFC", turn["text"])}
            for turn in citations
        ],
    }
    negative = checked(question, reply)["status"] == "withheld"
    reply["sources"] = [
        s for s, t in zip(reply["sources"], citations, strict=True) if t in matching
    ]
    joint = not matching or checked(question, reply)["status"] == "withheld"
    return {"speaker": not matching, "absence": negative, "joint": joint}


def cited_turns(conversation, row):
    turns = []
    for s, t in row["cited"]:
        key = f"session_{s + 1}"
        if (
            type(s) is not int
            or type(t) is not int
            or s not in row["hits"]
            or s < 0
            or key not in conversation
            or not 0 <= t < len(conversation[key])
        ):
            raise ValueError("Citation outside retrieved history")
        turns.append(conversation[key][t])
    if bool(turns) != (row["status"] == "answered"):
        raise ValueError("Missing or unexpected citation")
    return turns


def run(a):
    trial = json.loads(a.trial.read_bytes())
    state = json.loads(a.progress.read_bytes())
    if (
        state["inputs"] != trial["inputs"]
        or digest(a.data) != DATA
        or trial["inputs"]["data"] != DATA
    ):
        raise ValueError("Different benchmark run")
    items = json.loads(a.data.read_bytes())
    indices = sample(items)
    keys = [fingerprint([i, items[i]["qa"][j]["question"]]) for i, j in indices]
    inputs = trial["inputs"]
    if (
        fingerprint(keys) != inputs["jobs"]
        or fingerprint(indices) != inputs["indices"]
        or len(set(keys)) != 98
        or set(keys) != set(state["rows"])
    ):
        raise ValueError("Unexpected question set")
    rows = [
        {k: v for k, v in state["rows"][key].items() if k != "seconds"} for key in keys
    ]
    if fingerprint(rows) != trial["output_sha256"]:
        raise ValueError("Replies changed")
    frozen = []
    for (i, j), row in zip(indices, rows, strict=True):
        c = items[i]["conversation"]
        turns = cited_turns(c, row)
        flags = {}
        if turns:
            flags = screen(
                items[i]["qa"][j]["question"],
                (c["speaker_a"], c["speaker_b"]),
                turns,
                row["text"],
            )
        frozen.append(flags)
    if score(items, indices, rows) != trial["scores"]:
        raise ValueError("Original score mismatch")
    totals = {}
    for policy in ("speaker", "absence", "joint"):
        counts = Counter()
        for (i, j), row, flags in zip(indices, rows, frozen, strict=True):
            label = items[i]["qa"][j]
            held = flags.get(policy, False)
            if label["category"] == 5:
                counts["adversarial_withheld"] += int(held)
                counts["adversarial_attempts"] += int(bool(flags) and not held)
                continue
            matched = bool(flags) and evaluate(row["text"], label["answer"])["exact"]
            counts["answerable_withheld"] += int(held)
            counts["lost_exact"] += int(matched and held)
            counts["retained_exact"] += int(matched and not held)
        totals[policy] = counts
    return {
        "trial": digest(a.trial),
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "speaker_check",
                "absence_check",
                "conversation_transfer",
                "contrast_memory",
            )
        },
        "decisions": fingerprint(frozen),
        "counts": totals,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "trial", "progress", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["counts"])
