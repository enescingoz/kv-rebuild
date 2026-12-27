"""Freeze and score numbered-service questions independently of Qwen4 inference.

Each prompt is generated from the same deterministic prefix as the build.
A separate file contains only questions. No passage, offset or expected answer
from this script is given to the decoder.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .audit import compare_predictions, require
from .corpus import encoder, history
from .history import save_json, sha

RECORD = re.compile(
    r"^(\d\d:\d\d) Train (\d+) from (\w+) to (\w+), platform (\d+)\. (.+)\.\n",
    re.MULTILINE,
)
FRACTIONS = (0.001, 0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.77, 0.88, 0.995)
LENGTH_PROMPT = (
    "Write a 120-word training note for a new dispatcher. Explain how to read the "
    "timestamps, city pairs, platform numbers, and status notes in this log. "
    "Write in full sentences. Use plain English."
)


def generate(enc, n):
    ids, special = history(enc, n)
    require(len(special) >= 4, "The Oxford record must be present")
    text = enc.decode(ids.tolist())
    matches = list(RECORD.finditer(text))
    # Include any partial record at the boundary in the uniqueness check.
    counts = Counter(re.findall(r"^\d\d:\d\d Train (\d+)\b", text, re.MULTILINE))
    choices = [m for m in matches if counts[m[2]] == 1]
    require(len(choices) >= 12, "Insufficient distinct service numbers")
    require("turquoise" not in text and text.count("Oxford") == 1, "Unexpected log")
    source = ids.tobytes()

    def nearest(fraction):
        return min(choices, key=lambda m: abs(m.start() - fraction * len(text)))

    def position(match):
        row = np.array(enc.encode_ordinary(match[0]), dtype="<u4")
        byte = source.index(row.tobytes())
        require(byte % 4 == 0, "Unaligned record")
        offset = byte // 4
        require(
            np.array_equal(row, ids[offset : offset + len(row)]), "Incorrect record"
        )
        return offset

    cases = []

    def add(kind, tokens, prompt, answer):
        cases.append(
            {"kind": kind, "tokens": tokens, "prompt": prompt, "expected": answer}
        )

    for j, frac in enumerate(FRACTIONS):
        row = nearest(frac)
        target, city = (
            ("destination city", row[4]) if j % 2 else ("departure city", row[3])
        )
        add(
            "ordinary",
            [position(row)],
            f"What was the {target} for train {row[2]}? Output the city name only.",
            city,
        )
    first, last = nearest(0.08), nearest(0.92)
    add(
        "cross",
        [position(first), position(last)],
        f"In the order shown, give the arrival cities of trains {first[2]} and {last[2]}. "
        "Answer only with the two cities separated by a comma.",
        f"{first[4]}, {last[4]}",
    )
    absent = next(i for i in range(72936, 80000) if str(i) not in counts)
    add(
        "absent",
        [],
        f"From which city did train {absent} depart? Reply with only the city name, "
        "or UNKNOWN if this train number does not appear.",
        "UNKNOWN",
    )
    add(
        "absent",
        [],
        "From which station did the turquoise train depart? Reply with only the station name, "
        "or UNKNOWN if there is no such entry.",
        "UNKNOWN",
    )
    add(
        "reverse",
        [special[3][0]],
        "What color was the special service that departed from Oxford? Answer only with its color.",
        "ivory",
    )
    add("length", [], LENGTH_PROMPT, None)
    return {"count": n, "sha256": sha(ids), "cases": cases}


def prompts(suite):
    return {
        "prefix": suite["count"],
        "prefix_sha256": suite["sha256"],
        "questions": [x["prompt"] for x in suite["cases"] if x["expected"] is not None],
    }


def verify_prompts(task, prefix, prefix_sha256):
    require(
        set(task) == {"prefix", "prefix_sha256", "questions"}, "Expected questions only"
    )
    require(
        task["prefix"] == prefix and task["prefix_sha256"] == prefix_sha256,
        "Wrong question set for this prefix",
    )
    questions = task["questions"]
    require(
        isinstance(questions, list)
        and questions
        and all(isinstance(q, str) and q.strip() for q in questions)
        and len(set(questions)) == len(questions),
        "Expected unique text questions",
    )
    return questions


def normalized(answer):
    """Ignore case, whitespace and outer Markdown emphasis only."""
    text = " ".join(answer.split()).casefold()
    if text.startswith("**") and text.endswith("**"):
        text = text[2:-2].strip()
    return text


def score(suite, candidate, reference, enc=None):
    parity = compare_predictions(candidate, reference)
    verify_prompts(prompts(suite), candidate["prefix"], candidate["prefix_sha256"])
    cases = [c for c in suite["cases"] if c["expected"] is not None]
    counts = Counter()
    matches = Counter()
    outcomes = []
    require(len(candidate["results"]) == len(cases), "Missing question")
    for c, result in zip(cases, candidate["results"], strict=True):
        require(result["prompt"] == c["prompt"], "Changed question")
        if enc is not None:
            ids = [s["token"] for s in result["steps"] if not s["stop"]]
            require(
                enc.decode(ids) == result["answer"],
                "Answer text differs from generated IDs",
            )
        ok = bool(result["steps"][-1]["stop"]) and normalized(
            c["expected"]
        ) == normalized(result["answer"])
        counts[c["kind"]] += 1
        matches[c["kind"]] += ok
        outcomes.append(ok)
    return {
        "parity": parity,
        "scores": {name: [matches[name], count] for name, count in counts.items()},
        "correct": outcomes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--at", required=True, type=int)
    p.add_argument("--questions", type=Path)
    p.add_argument("--query", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not (
        args.query
        and args.reference
        and not args.questions
        or args.questions
        and not args.query
        and not args.reference
    ):
        p.error("Use --questions to prepare, or --query and --reference to score")
    enc = encoder(args.model)
    suite = generate(enc, args.at)
    if args.questions:
        save_json(args.questions, prompts(suite))
        save_json(args.output, suite)
    else:
        result = score(
            suite,
            json.loads(args.query.read_bytes()),
            json.loads(args.reference.read_bytes()),
            enc,
        )
        print(result)
        save_json(args.output, result)


if __name__ == "__main__":
    main()
