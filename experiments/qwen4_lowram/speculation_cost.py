"""Bound the immediate extra logical reads attributable to rejected drafts."""

import json
from pathlib import Path

from .rounds import DEMAND, verify_rounds


def budget(rounds):
    total = extra_kv = extra_expert = rejected = committed = 0
    for r in rounds:
        committed += r["kept"]
        total += r["expert_file_bytes"] + r["kv_union_bytes"]
        if r["proposal"] is not None and r["kept"] == 1:
            rejected += 1
            extra_kv += r["kv_union_bytes"] - r["kv_bytes"][0]
            extra_expert += min(
                r["expert_file_bytes"], r["expert_union_bytes"] - DEMAND
            )
    return {
        "passes": len(rounds),
        "committed": committed,
        "rejected": rejected,
        "read_bytes": total,
        "avoidable_kv": extra_kv,
        "expert_upper_bound": extra_expert,
    }


def audit(path):
    data = json.loads(path.read_text())
    rounds = []
    for result in data["results"]:
        verify_rounds(result, data["limit"], data["expert_slots"], joint=True)
        rounds.extend(result["rounds"])
    return budget(rounds)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[2] / "runs/qwen4/524288/chat/joint"
    for path in sorted(folder.glob("*.json")):
        print(path.stem, json.dumps(audit(path)))
