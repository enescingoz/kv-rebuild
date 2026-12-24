"""Replay a fixed proposal policy against earlier traces, without timing inference."""

import argparse
import json
from pathlib import Path

from dense_reference import digest
from verified_tree import accept, suggestions


def coverage(result):
    branches = result["branches"]
    n = result["identity"]["tokens"]
    if len(branches) != 3 or not all(
        row["question"] == i and len(row["scores"]) == 4 and row["prefix"] == n
        for i, row in enumerate(branches)
    ):
        raise ValueError("Need three four-token replies to the same history")
    outputs = [[s["token"] for s in row["scores"]] for row in branches]
    if any(type(t) is not int or t < 0 for seq in outputs for t in seq):
        raise ValueError("Invalid token ID")
    paths = suggestions(outputs[0])
    accepted = []
    for row in branches[1:]:

        def oracle(path, row=row):
            scores = row["scores"]
            if tuple(s["token"] for s in scores[: len(path)]) != path:
                raise ValueError("Unobserved branch")
            return scores[len(path)]

        scores, leaf = accept(paths, oracle)
        if scores != row["scores"][: len(leaf) + 1]:
            raise ValueError("Trace mismatch")
        accepted.append(len(leaf))
    passes = 4 - min(accepted)
    if "verification" in result:
        live = result["verification"]
        if (
            live["passes"] != passes
            or [live["accepted_proposals"][s] for s in ("1", "2")] != accepted
        ):
            raise ValueError("Observed pass count differs from replay")
    elif result.get("after_all_tokens") is not True:
        raise ValueError("Predictions must follow the entire prefix")
    return {
        "tokens": n,
        "states_per_prompt": len(paths),
        "accepted": accepted,
        "scans_individually": [4 - c for c in accepted],
        "scans_shared": passes,
        "scans_including_first_request": 4 + passes,
        "single_step_states_after_initial_pass": 6 - sum(accepted),
        "total_states_after_warmup": 2 * len(paths) + 6 - sum(accepted),
        "observed_execution": "verification" in result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("traces", type=Path, nargs="+")
    a = p.parse_args()
    rows = [
        {"trace": digest(t), **coverage(json.loads(t.read_bytes()))} for t in a.traces
    ]
    if len({r["tokens"] for r in rows}) != len(rows):
        p.error("Duplicate trace length")
    with a.out.open("x") as f:
        json.dump(
            {
                "script": digest(Path(__file__)),
                "policy": digest(Path(__file__).with_name("verified_tree.py")),
                "traces": rows,
            },
            f,
            indent=2,
        )
        f.write("\n")
