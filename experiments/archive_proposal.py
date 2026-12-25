"""Simulate a suffix draft against frozen greedy replies without reading future IDs."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from cone import Tape
from dense_reference import QUESTIONS, digest
from experiment import encode
from native import DEFAULT_MODEL
from page_holdout import sample


def propose(history, seen, limit):
    """Choose the most recent longest suffix with at least one archived follower."""
    if not seen or not 0 <= limit <= 3:
        raise ValueError("Invalid prefix or horizon")
    if not limit:
        return []
    # One aligned comparison per possible final token. No cross-boundary matches.
    hits = np.flatnonzero(history[:-1] == seen[-1])
    for k in range(2, min(len(seen), 16) + 1):
        legal = hits[hits >= k - 1]
        matches = legal[history[legal - k + 1] == seen[-k]]
        if not len(matches):
            break
        hits = matches
    if not len(hits):
        return []
    start = int(hits[-1]) + 1
    return history[start : start + limit].tolist()


def replay(history, prompt, target):
    seen = list(prompt)
    c = Counter(scans=0, nonempty=0, drafted=0, accepted=0)
    i = 0
    while i < len(target):
        draft = propose(history, seen, min(3, len(target) - i - 1))
        c.update(scans=1, nonempty=int(bool(draft)), drafted=len(draft))
        for token in draft:
            if token != target[i]:
                break
            i += 1
            c["accepted"] += 1
            seen.append(token)
        # The first mismatch, or the bonus token, always comes from the target.
        seen.append(target[i])
        i += 1
    if c["scans"] + c["accepted"] != len(target) or seen != list(prompt) + list(target):
        raise ValueError("Invalid accepted prefix")
    return c


def run(a):
    def load(name):
        return json.loads((a.runs / (name + ".json")).read_bytes())

    audit = load("prefix-audit-1048576")
    controls = {row["tokens"]: row for row in audit["prefixes"]}
    controls[262144] = load("audit-262144")
    extra = load("page-holdout")
    if digest(a.tape) != extra["archive_sha256"] or extra["teacher_forced_steps"] != 2:
        raise ValueError("Use the frozen tape and paired holdout")
    tape = Tape(a.tape.read_bytes())
    tok = Tokenizer.from_file(str(a.tokenizer))
    results = {}
    for n, control in sorted(controls.items()):
        path = a.runs / f"probe-{n}-after.json"
        trial = json.loads(path.read_bytes())
        history = tape.read(0, n)
        if (
            control["probe_sha256"] != digest(path)
            or not trial["after_all_tokens"]
            or sha256(history.tobytes()).hexdigest()
            != trial["identity"]["input_sha256"]
        ):
            raise ValueError("Wrong prefix or trace")
        counts = Counter()
        for i, (record, witness, q) in enumerate(
            zip(trial["branches"], control["branches"], QUESTIONS, strict=True)
        ):
            prompt = encode(tok, q)
            if (
                record["prefix"] != n
                or record["question"] != i
                or witness["question"] != i
                or record["scores"] != witness["scores"]
                or len(prompt) != record["input_tokens"]
                or len(witness["scores"]) != 4
            ):
                raise ValueError("Different query or target")
            counts.update(
                replay(history, prompt, [s["token"] for s in witness["scores"]])
            )
        results[n] = {"probe": digest(path), **counts}
    n = extra["identity"]["tokens"]
    sequences = sample(tape, n, 2)
    if (
        list(sequences) != extra["start_offsets"]
        or n != 262144
        or extra["archive_sha256"] != digest(a.tape)
    ):
        raise ValueError("Different forced prompts")
    history = tape.read(0, n)
    forced = Counter()
    for (prompt, next_id), (x, y) in zip(
        sequences.values(), extra["reference"], strict=True
    ):
        forced.update(
            cases=1,
            first_match=int(propose(history, prompt, 1) == [x["token"]]),
            second_match=int(propose(history, prompt + next_id, 1) == [y["token"]]),
            greedy_input=int(next_id == [x["token"]]),
        )
    return {
        "script": digest(Path(__file__)),
        "tokenizer": digest(a.tokenizer),
        "controls": {
            s: digest(a.runs / (s + ".json"))
            for s in ("page-holdout", "audit-262144", "prefix-audit-1048576")
        },
        "greedy": results,
        "source_forced": forced,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_MODEL / "tokenizer.json")
    p.add_argument("--runs", type=Path, default=Path("runs/research"))
    p.add_argument("--tape", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["greedy"], result["source_forced"])
