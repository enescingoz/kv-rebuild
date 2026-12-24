"""Paired comparison of a deterministic calendar tool with the fixed reader."""

import argparse
import json
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter

import elapsed_time
from memory_qa import evaluate


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def group(question):
    key = sha256(("calendar-v1/" + question).encode()).digest()[0]
    return "development" if key < 96 else "evaluation"


def summary(rows):
    pos = [r for r in rows if not r["unanswerable"]]
    neg = [r for r in rows if r["unanswerable"]]
    return {
        "questions": len(rows),
        "answerable": len(pos),
        "routed": sum(r["used"] for r in rows),
        "before": sum(r["before"] for r in pos),
        "after": sum(r["after"] for r in pos),
        "gained": sum(r["after"] and not r["before"] for r in pos),
        "lost": sum(not r["after"] and r["before"] for r in pos),
        "correct_refusals_before": sum(r["before"] for r in neg),
        "correct_refusals_after": sum(r["after"] for r in neg),
    }


def run(pack, data, baseline):
    samples = json.loads(pack.read_bytes())["samples"]
    start = perf_counter()
    predictions = [
        elapsed_time.answer(s["question"], s["date"], s["evidence"]) for s in samples
    ]
    elapsed = perf_counter() - start
    reader = json.loads(baseline.read_bytes())
    if (
        digest(pack) != reader["sha256"]["pack"]
        or digest(data) != reader["sha256"]["dataset"]
    ):
        raise ValueError("Expected the same evidence and dataset as the original run")
    labels = json.loads(data.read_bytes())
    details = []
    for i, (item, pred, ref, base) in enumerate(
        zip(samples, predictions, labels, reader["queries"], strict=True)
    ):
        absent = ref["question_id"].endswith("_abs")
        if (
            ref["question"] != item["question"]
            or ref["question_date"] != item["date"]
            or base["row"] != i
            or base["unanswerable"] != absent
        ):
            raise ValueError("Question order changed")
        metric = "abstained" if absent else "exact"
        before = base[metric]
        after = before
        if pred:
            after = evaluate(pred["text"], None if absent else ref["answer"])[metric]
        details.append(
            {
                "row": i,
                "split": group(item["question"]),
                "eligible": bool(elapsed_time.UNITS.match(item["question"])),
                "unanswerable": absent,
                "before": before,
                "after": after,
                "used": bool(pred),
                "offsets": [[x["header"], x["start"], x["end"]] for x in pred["events"]]
                if pred
                else [],
            }
        )
    eligible = [d for d in details if d["eligible"]]
    return {
        "sha256": {
            "pack": digest(pack),
            "reader": digest(baseline),
            "dataset": digest(data),
            "tool": digest(Path(elapsed_time.__file__)),
        },
        "seconds": elapsed,
        "all": summary(details),
        "eligible": summary(eligible),
        **{
            key: summary([r for r in eligible if r["split"] == key])
            for key in ("development", "evaluation")
        },
        "queries": eligible,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pack", "data", "baseline", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    result = run(a.pack, a.data, a.baseline)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print({k: v for k, v in result.items() if k not in ("sha256", "queries")})
