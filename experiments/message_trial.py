"""Measure marked-turn coverage with a matched citation count or a fixed limit."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from citation_audit import audit_row, digest, source_key
from contrast_memory_eval import stream
from message_rank import rank


def orders(samples, rankings):
    result = []
    for sample, ranking in zip(samples, rankings, strict=True):
        args = (
            sample["records"],
            ranking["methods"]["fused"]["sessions"],
            sample["question"],
        )
        result.append((rank(*args, overlap_only=True), rank(*args)))
    return result


def coverage(row, records, indices):
    need = set(row["answer_session_ids"])
    if not need or row["question_id"].endswith("_abs"):
        raise ValueError("Expected answerable question")
    found = []
    for i in indices:
        s, t, _, _ = source_key(records[i])
        key = row["haystack_session_ids"][s]
        if key in need and row["haystack_sessions"][s][t].get("has_answer") is True:
            found.append(key)
    return {
        "count": len(indices),
        "relevant": len(found),
        "complete": need <= set(found),
    }


def compare(row, sample, trial, order):
    records = sample["records"]
    mapping = {source_key(r): i for i, r in enumerate(records)}
    cited = [mapping[source_key(r)] for r in trial["sources"]]
    m = len(cited)
    overlap, ranked = order
    choices = {
        "model": cited,
        "overlap": overlap[:m],
        "matched": ranked[:m],
        "overlap5": overlap[:5],
        "rank5": ranked[:5],
        "rank10": ranked[:10],
    }
    scores = {k: coverage(row, records, v) for k, v in choices.items()}
    if scores["model"]["complete"] != trial["labelled_turns"]:
        raise ValueError("Cited turn mismatch")
    return scores


def totals(items):
    stats = {}
    for row in items:
        for k, v in row.items():
            base = row["model"]["complete"]
            counts = stats.setdefault(k, Counter())
            counts.update(v)
            counts["gained"] += v["complete"] and not base
            counts["lost"] += base and not v["complete"]
    return stats


def run(a):
    pack = json.loads(a.pack.read_bytes())
    ranks = json.loads(a.rankings.read_bytes())
    if not ranks["complete"] or digest(a.rankings) != pack["rankings"]:
        raise ValueError("Different ranking file")
    start = perf_counter()
    ordered = orders(pack["samples"], ranks["queries"])
    elapsed = perf_counter() - start
    # Finish ranking all questions before opening the answer key or previous replies.
    trial = json.loads(a.trial.read_bytes())
    baseline = json.loads(a.baseline.read_bytes())
    hashes = {
        k: digest(getattr(a, k))
        for k in ("pack", "rankings", "trial", "data", "baseline")
    }
    if (
        hashes["data"] != pack["dataset"]
        or trial["sha256"]["dataset"] != hashes["data"]
        or trial["sha256"]["pack"] != hashes["pack"]
        or trial["sha256"]["rankings"] != hashes["rankings"]
        or baseline["sha256"]["reader"] != trial["sha256"]["reader"]
        or baseline["sha256"]["dataset"] != hashes["data"]
        or baseline["sha256"]["rankings"] != hashes["rankings"]
        or len(ordered) != 500
    ):
        raise ValueError("Different trial inputs")
    memberships = [
        j for j, arc in enumerate(ranks["archives"]) for _ in range(arc["histories"])
    ]
    rows = []
    excluded = 0
    for i, (row, sample, rank_entry, reader, base, order, j) in enumerate(
        zip(
            stream(a.data),
            pack["samples"],
            ranks["queries"],
            trial["queries"],
            baseline["queries"],
            ordered,
            memberships,
            strict=True,
        )
    ):
        size = ranks["archives"][j]["tokens_verified"]
        if (
            size != 4194304
            or j != sample["archive"]
            or rank_entry["row"] != i
            or reader["row"] != i
            or base["row"] != i
        ):
            raise ValueError("Mismatched row or archive")
        # The existing audit verifies the source text, roles, dates, scope and labels.
        check = audit_row(
            row,
            sample,
            rank_entry,
            reader,
            base,
            size,
        )
        if check["stage"] == "missing_answer":
            excluded += 1
            continue
        rows.append(compare(row, sample, reader, order))
    if (len(rows), excluded) != (470, 30):
        raise ValueError("Unexpected split")
    hashes["rank_code"] = digest(Path(__file__).with_name("message_rank.py"))
    hashes["script"] = digest(Path(__file__))
    hashes["terms_code"] = digest(Path(__file__).with_name("contrast_memory.py"))
    return {
        "sha256": hashes,
        "questions": len(rows),
        "excluded": excluded,
        "ranking_s": elapsed,
        "excerpts": sum(len(s["records"]) for s in pack["samples"]),
        "scores": totals(rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "pack", "rankings", "trial", "baseline", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    report = run(a)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["scores"])
