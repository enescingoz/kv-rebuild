"""Distinguish a missing quantity from an explicit zero in a cited memory reply."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from contrast_memory import concepts
from contrast_memory_eval import digest, stream
from duration_score import compare
from elapsed_time import UNITS
from time_check import fingerprint
from time_trial import plan, score, summarize, validate

EMPTY = re.compile(r"(?:0|zero|none|never)[.!]?", re.IGNORECASE)
ZERO = re.compile(
    r"\b(?:zero|none|nothing)\b|(?<![\w.,:+-])0(?!\w|[.,:]\d)|\bno\s+(?!more\b|longer\b|idea\b|information\b|record\b|evidence\b|way\b)",
    re.IGNORECASE,
)
NEVER = re.compile(r"\bnever\b", re.IGNORECASE)
SPLIT = re.compile(
    r"(?<!\d)[.!;\n]|[.!;\n](?!\d)|\b(?:but|however|whereas)\b", re.IGNORECASE
)
COMMON = set(
    concepts(
        "many much often different total during last now current currently ever previously first year month week day time number also have get got do did doing earlier any yet really still"
    )
)


def checked(question, reply):
    """Take an already scope-checked reply. A lexical witness is necessary, not sufficient."""
    if reply["status"] != "answered" or not EMPTY.fullmatch(reply["text"].strip()):
        return reply
    marker = NEVER if reply["text"].strip().lower().startswith("never") else ZERO
    query = set(concepts(question)) - COMMON
    for source in reply["sources"]:
        if source["role"] != "user":
            continue
        for sentence in SPLIT.split(source["text"]):
            if "?" in sentence or not marker.search(sentence):
                continue
            if query and len(set(concepts(sentence)) & query) >= min(2, len(query)):
                return reply
    return {
        "status": "withheld",
        "text": "",
        "sources": [],
        "reason": "no_explicit_negative",
    }


def run(a):
    data = json.loads(a.progress.read_bytes())
    ref = json.loads(a.trial.read_bytes())
    jobs = plan(a)
    predictions = data["predictions"]
    if (
        len(jobs) != 559
        or len(predictions) != len(jobs)
        or data["identity"] != ref["sha256"]
        or digest(a.data) != ref["sha256"]["dataset"]
        or digest(a.pack) != ref["sha256"]["pack"]
        or digest(a.controls) != ref["sha256"]["controls"]
    ):
        raise ValueError("Different trial")
    frozen = []
    for job, pred in zip(jobs, predictions, strict=True):
        validate(job, pred)
        if job[0] != "restricted":
            continue
        case = job[2]
        candidate = {
            "text": pred["text"],
            "status": pred["status"],
            "sources": [case["records"][i] for i in pred["indices"]],
        }
        frozen.append(checked(case["question"], candidate)["status"])
    if len(frozen) != 500:
        raise ValueError("Missing decisions")
    baseline = summarize(stream(a.data), jobs, predictions)
    if any(ref[k] != v for k, v in baseline.items()):
        raise ValueError("Scoring differs from saved run")
    counts = defaultdict(Counter)
    kinds = defaultdict(Counter)
    duration = Counter()
    for i, (row, state) in enumerate(zip(stream(a.data), frozen, strict=True)):
        pred = predictions[i]
        group, old = score(row, jobs[i][2], pred, True)
        c = counts[group]
        c.update(
            questions=1,
            original_answers=old["answered"],
            withheld=int(state == "withheld"),
            answers=int(state == "answered"),
            unknown=old["unknown"],
            invalid=old["invalid"],
            insufficient_history=old["insufficient_history"],
        )
        if group == "eligible":
            kind = row["question_type"]
            c.update(
                exact=int(state == "answered" and old["exact"]),
                exact_marked=int(state == "answered" and old["exact_marked"]),
                lost_exact=int(state == "withheld" and old["exact"]),
            )
            kinds[kind].update(
                questions=1,
                available=old["shown_marked"],
                cited=old["marked"],
                answered=old["answered"],
                exact=old["exact"],
                exact_marked=old["exact_marked"],
                withheld=int(state == "withheld"),
            )
            if kind == "temporal-reasoning" and UNITS.match(row["question"]):
                result = compare(row["question"], pred["text"], row["answer"])
                duration.update(
                    questions=1,
                    parseable_labels=int(result["accepted_values"] > 0),
                    exact=old["exact"],
                    unit_match=int(result["match"]),
                    unit_marked=int(result["match"] and old["marked"]),
                )
    return {
        "script": digest(Path(__file__)),
        "trial": digest(a.trial),
        "decisions": fingerprint(frozen),
        "groups": counts,
        "original_by_type": kinds,
        "original_temporal_durations": duration,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data",
        "pack",
        "manifest",
        "controls",
        "audit",
        "trial",
        "progress",
        "out",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    report = run(a)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["groups"])
