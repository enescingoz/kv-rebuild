"""Test one explicit alternate JSON form on frozen replies, leaving strict scores intact."""

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from contrast_memory_eval import digest
from longmemeval import DATA_SHA
from operand_trial import measure
from quantity_plan import MODES, parse
from quantity_trial import audit, prepare
from time_check import fingerprint


def alternate(task, reply):
    """Allow ["42", source, ...] without treating a bare list of IDs as an answer."""
    original = parse(task, reply, "direct")
    if original[0] != "invalid":
        return original
    try:
        values = json.loads(reply)
    except (ValueError, TypeError, RecursionError):
        return original
    if (
        not isinstance(values, list)
        or len(values) < 2
        or not isinstance(values[0], str)
        or not re.fullmatch(r"0|[1-9][0-9]{0,6}", values[0])
    ):
        return original
    return parse(task, json.dumps(["answer", int(values[0]), *values[1:]]), "direct")


def run(a):
    previous = json.loads(a.trial.read_bytes())
    state = json.loads(a.trial.with_suffix(".progress.json").read_bytes())
    inputs = state["inputs"]
    if (
        inputs != previous["inputs"]
        or inputs["synthetic"]
        or inputs["data"] != DATA_SHA
        or digest(a.data) != DATA_SHA
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in inputs["scripts"].items()
        )
    ):
        raise ValueError("Require original inputs and measurement code")
    tasks = prepare(a.data, False)
    if inputs["tasks"] != fingerprint([(i, str(asdict(t))) for i, t in tasks.items()]):
        raise ValueError("Different task geometry")
    rows = state["rows"]
    if len(rows) != len(tasks) * len(MODES):
        raise ValueError("Incomplete run")
    before, updates, statuses = {}, {}, {}
    counts = Counter()
    for i, t in tasks.items():
        before[i] = {}
        for mode in MODES:
            k = fingerprint([i, mode, t.chat(mode)])
            reply = rows[k]["reply"]
            status, result = parse(t, reply, mode)
            before[i][mode] = result
            if mode == "direct":
                changed, new = alternate(t, reply)
                counts[status + "_to_" + changed] += 1
                statuses[i] = {"alternate": changed}
                updates[i] = {"alternate": new}
    original = fingerprint(
        [
            (i, str(asdict(d["direct"])), str(asdict(d["plan"])))
            for i, d in before.items()
        ]
    )
    if original != previous["answers"]:
        raise ValueError("Strict decisions differ")
    # The original digest covers parsed decisions only. Include all raw reply
    # fingerprints here because changed invalid strings can now matter.
    raw = fingerprint({k: r["reply"] for k, r in rows.items()})
    answers = fingerprint(
        [(i, str(asdict(d["alternate"]))) for i, d in updates.items()]
    )
    scores = measure(a.data, False, updates)
    outcomes = audit(a.data, False, tasks, statuses)
    for group, table in scores.items():
        cnt = table["alternate"]
        cnt["invalid"] = outcomes[group]["alternate_invalid"]
        if group.endswith("_missing"):
            cnt["refusals"] = outcomes[group]["alternate_declined"]
        if cnt["attempts"] != outcomes[group]["alternate_answered"]:
            raise ValueError("Inconsistent number of attempts")
    return {
        "trial_sha256": digest(a.trial),
        "script_sha256": digest(Path(__file__)),
        "replies": raw,
        "outputs": answers,
        "transitions": counts,
        "scores": scores,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "trial", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh report path")
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
