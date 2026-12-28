"""Audit forced multi-row draft cuts using the three saved full-cache references."""

import json
from pathlib import Path

from .rewind_report import REFERENCES, ROOT, prediction_hash

REPORT = ROOT.parents[1] / "research" / "blocks.json"


def layout(n):
    """Exercise full acceptance and every shorter prefix before shortening the tail."""
    if n < 2:
        raise ValueError("At least two predictions are needed")
    cases = [(w, k) for w in range(8, 1, -1) for k in range(1, w + 1)]
    i = 0
    while n:
        width, keep = cases[i % len(cases)]
        if n <= width:
            width = keep = n
        # A final singleton would not exercise speculation.
        if n - keep == 1:
            keep -= 1
        yield width, keep
        n -= keep
        i += 1


def audit(reports):
    if set(reports) != set(REFERENCES):
        raise ValueError("Missing or unknown chat")
    summary = {}
    for name, file in REFERENCES.items():
        ref = json.loads((ROOT / file).read_bytes())
        saved = json.loads(
            (REPORT.parent / "rewind" / f"{name}-report.json").read_bytes()
        )
        r = reports[name]
        steps = ref["results"][saved["turn"]]["steps"]
        n = len(steps) - 1
        if (
            r["predictions"] != n
            or r["turn"] != saved["turn"]
            or r["anchor"] != steps[0]["offset"]
            or r["prediction_sha256"] != prediction_hash(steps[1:])
            or r["state_hashes_sha256"] != saved["state_hashes_sha256"]
            or type(r["peak_bytes"]) is not int
            or r["peak_bytes"] < 1
        ):
            raise ValueError("Wrong full-cache reference or state trace")
        naive = shared = evaluated = rejected = 0
        plan = list(layout(n))
        if len(r["passes"]) != len(plan) or len(set(plan)) != 35:
            raise ValueError("Incomplete coverage of draft cuts")
        for row, (w, k) in zip(r["passes"], plan):
            width, keep, traffic, union = row
            if (width, keep) != (w, k) or any(
                type(i) is not int for i in [width, keep, union, *traffic]
            ):
                raise ValueError("Unexpected draft acceptance")
            if (
                len(traffic) != width
                or not all(0 < t <= 10 * 512 * 8192 and t % 8192 == 0 for t in traffic)
                or not max(traffic) <= union <= sum(traffic)
                or union % 8192
            ):
                raise ValueError("Invalid KV byte count")
            naive += sum(traffic)
            shared += union
            evaluated += width
            rejected += int(keep < width)
        summary[name] = {
            "predictions": n,
            "passes": len(plan),
            "forced_rejections": rejected,
            "checked_tensors": 102 * len(plan),
            "evaluated": evaluated,
            "separate_bytes": naive,
            "union_bytes": shared,
            "peak_bytes": r["peak_bytes"],
        }
    return summary


if __name__ == "__main__":
    import sys

    path = Path(sys.argv[1]) if sys.argv[1:] else REPORT
    print(json.dumps(audit(json.loads(path.read_bytes())), indent=2))
