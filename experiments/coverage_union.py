"""At a fixed top-ten budget, does a second search method recover missing sessions?"""

import argparse
import json
from pathlib import Path

from contrast_memory import ContrastIndex, build


def fill(top, backup, lo, hi, budget=10):
    """Keep the first results. Fill the remaining slots in backup rank order."""
    top = list(map(int, top))
    if (
        not 0 <= lo < hi
        or not len(top) <= budget <= hi - lo
        or len(top) != len(set(top))
        or not all(lo <= i < hi for i in top)
    ):
        raise ValueError("Invalid session range, primary list or budget")
    seen = set(top)
    for i in backup:
        i = int(i)
        if not lo <= i < hi:
            raise ValueError("Backup search escaped scope")
        if i not in seen:
            top.append(i)
            seen.add(i)
    if len(seen) != hi - lo:
        raise ValueError("Incomplete backup ranking")
    return top[:budget]


def summary(rows):
    return {
        "n": len(rows),
        "reranked": sum(r["reranked"] for r in rows),
        "speaker": sum(r["speaker"] for r in rows),
        "combined": sum(r["combined"] for r in rows),
        "gained": sum(r["combined"] and not r["reranked"] for r in rows),
        "lost": sum(r["reranked"] and not r["combined"] for r in rows),
    }


def run(path):
    from contrast_memory_eval import DEV, ROOT, digest, needed_rank, stream

    source = ROOT / "runs/overnight/public-qa.json"
    ref = json.loads(source.read_bytes())
    if digest(path) != ref["sha256"]["dataset"] or not ref["complete"]:
        raise ValueError("Use the frozen data and search results")
    folds = [
        i not in DEV
        for i, group in enumerate(ref["archives"])
        for _ in range(group["histories"])
    ]
    results = []
    for i, (row, query) in enumerate(zip(stream(path), ref["queries"], strict=True)):
        if i != query["row"]:
            raise ValueError("Different question order")
        sessions = row["haystack_sessions"]
        turns = [
            [(t["role"] == "user", t["content"]) for t in messages]
            for messages in sessions
        ]
        ranked = ContrastIndex(build(turns)).rank(row["question"])["speaker"]
        original = query["methods"]["fused"]
        merged = fill(original["sessions"], ranked, 0, len(sessions))
        if row["question_id"].endswith("_abs"):
            continue
        remaining = [j for j in ranked if j not in merged]
        after = needed_rank(merged + remaining, row, 0)
        if (after <= 5) != (original["own"] <= 5):
            raise ValueError("Primary top five changed")
        results.append(
            {
                "row": i,
                "held_out": folds[i],
                "reranked": original["own"] <= 10,
                "speaker": needed_rank(ranked, row, 0) <= 10,
                "combined": after <= 10,
            }
        )
    return {
        "reference_sha256": digest(source),
        "data_sha256": digest(path),
        "budget": 10,
        "all": summary(results),
        "held_out": summary([r for r in results if r["held_out"]]),
        "changes": [
            {"row": r["row"], "gained": r["combined"]}
            for r in results
            if r["combined"] != r["reranked"]
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    report = run(a.data)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["all"], report["held_out"])
