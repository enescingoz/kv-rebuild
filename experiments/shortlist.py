"""Shorten a private, verified message pack without changing any selected spans."""

import argparse
import json
import os
from pathlib import Path

from citation_audit import digest, source_key
from message_rank import rank


def select(records, sessions, question, limit):
    """Keep the best matches in the original chronological order."""
    if type(limit) is not int or limit < 1 or limit > len(records):
        raise ValueError("Expected a positive, available excerpt count")
    if len({source_key(r) for r in records}) != len(records):
        raise ValueError("Repeated source range")
    order = rank(records, sessions, question, overlap_only=True)
    return [records[i] for i in sorted(order[:limit])]


def run(a):
    original = json.loads(a.pack.read_bytes())
    rankings = json.loads(a.rankings.read_bytes())
    if (
        "shortlist" in original
        or not rankings["complete"]
        or original["rankings"] != digest(a.rankings)
        or original["dataset"] != rankings["sha256"]["dataset"]
        or original["selection_code"]
        != digest(Path(__file__).with_name("cited_reader.py"))
        or len(original["samples"]) != 500
    ):
        raise ValueError("Use the original full pack and matching rankings")
    samples = []
    for i, (sample, row) in enumerate(
        zip(original["samples"], rankings["queries"], strict=True)
    ):
        if row["row"] != i:
            raise ValueError("Ranking order mismatch")
        hits = row["methods"]["fused"]["sessions"]
        selected = select(sample["records"], hits, sample["question"], a.limit)
        samples.append({**sample, "records": selected})
    return {
        **original,
        "samples": samples,
        "shortlist": {
            "limit": a.limit,
            "method": "overlap",
            "original": digest(a.pack),
            "script": digest(Path(__file__)),
            "rank_code": digest(Path(__file__).with_name("message_rank.py")),
            "terms_code": digest(Path(__file__).with_name("contrast_memory.py")),
        },
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pack", "rankings", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--limit", type=int, default=5)
    a = p.parse_args()
    result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, ensure_ascii=False)
        f.write("\n")
    print(
        len(result["samples"]),
        "questions",
        a.limit,
        "excerpts per question",
        digest(a.out),
    )
