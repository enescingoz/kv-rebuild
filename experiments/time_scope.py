"""Retrieve from one authorized history as it existed at a supplied timestamp."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from contrast_memory_eval import digest, stream
from lexical_archive import ContrastIndex, index_history
from turn_calendar import timestamp


def visible(dates, current):
    """Minute resolution, inclusive cutoff. The caller supplies a consistent timezone."""
    cutoff = timestamp(current)
    return [i for i, stamp in enumerate(dates) if timestamp(stamp) <= cutoff]


def rank(sessions, dates, question, current):
    """Exclude future sessions before computing any document statistics."""
    if len(sessions) != len(dates):
        raise ValueError("Expected dates for one complete history")
    ids = visible(dates, current)
    if not ids:
        return []
    index = ContrastIndex(index_history(sessions[i] for i in ids))
    return [ids[i] for i in index.rank(question)["speaker"]]


def run(data, rankings):
    from longmemeval import DATA_SHA

    saved = json.loads(rankings.read_bytes())
    if (
        digest(data) != DATA_SHA
        or saved["sha256"]["dataset"] != DATA_SHA
        or not saved["complete"]
    ):
        raise ValueError("Expected pinned histories and rankings")
    totals = Counter()
    started = perf_counter()
    for i, (item, old) in enumerate(zip(stream(data), saved["queries"], strict=True)):
        dates = item["haystack_dates"]
        now = item["question_date"]
        allowed = visible(dates, now)
        earlier = set(allowed)
        if i != old["row"]:
            raise ValueError("Mismatched ranking order")
        previous = old["methods"]["fused"]["sessions"]
        if len(set(previous)) != 5 or any(not 0 <= j < len(dates) for j in previous):
            raise ValueError("Invalid prior results")
        late = set(previous) - earlier
        totals["questions"] += 1
        totals["sessions"] += len(dates)
        totals["with_later"] += len(allowed) < len(dates)
        totals["later_sessions"] += len(dates) - len(allowed)
        totals["later_day"] += sum(day[:10] > now[:10] for day in dates)
        totals["empty"] += not allowed
        totals["fewer_than_five"] += len(allowed) < 5
        totals["previous_with_later"] += bool(late)
        totals["previous_later_hits"] += len(late)
        totals["same_time"] += now in dates
        # Pass only the authorized session bodies and roles to retrieval.
        sessions = [
            [{"role": m["role"], "content": m["content"]} for m in session]
            for session in item["haystack_sessions"]
        ]
        order = rank(sessions, dates, item["question"], now)
        if sorted(order) != allowed:
            raise ValueError("Out-of-scope or missing session")
        # The paired control intentionally includes all dates. Its index is
        # never passed to the restricted search.
        original = (
            ContrastIndex(index_history(sessions))
            .rank(item["question"])["speaker"]
            .tolist()
            if len(allowed) < len(sessions)
            else order
        )
        totals["original_later_hits"] += len(set(original[:5]) - earlier)
        totals["original_with_later"] += bool(set(original[:5]) - earlier)
        totals["filtered_later_hits"] += len(set(order[:5]) - earlier)
        if (i + 1) % 50 == 0:
            print(i + 1, round(perf_counter() - started, 1), flush=True)
        if item["question_id"].endswith("_abs"):
            continue
        names = item["haystack_session_ids"]
        required = set(item["answer_session_ids"])
        if not required or not required <= set(names) or len(names) != len(dates):
            raise ValueError("Invalid source labels")
        totals["answerable"] += 1
        possible = required <= {names[j] for j in allowed}
        totals["required_later"] += not possible
        for k in (5, 10):
            before = required <= {names[j] for j in original[:k]}
            masked = required <= {names[j] for j in original[:k] if j in earlier}
            after = required <= {names[j] for j in order[:k]}
            totals[f"original{k}"] += before
            totals[f"masked{k}"] += masked
            totals[f"complete{k}"] += after
            totals[f"eligible_before{k}"] += possible and before
            totals[f"eligible_gained{k}"] += possible and after and not before
            totals[f"eligible_lost{k}"] += possible and before and not after
    if totals["questions"] != 500 or totals["answerable"] != 470:
        raise ValueError("Missing rows")
    return {
        "dataset": DATA_SHA,
        "rankings": digest(rankings),
        "scripts": {
            name: digest(Path(__file__).with_name(name + ".py"))
            for name in (
                "time_scope",
                "turn_calendar",
                "contrast_memory",
                "lexical_archive",
            )
        },
        "totals": dict(totals),
        "seconds": perf_counter() - started,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "rankings", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    result = run(a.data, a.rankings)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["totals"])
