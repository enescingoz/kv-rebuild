"""Check identical prompts and greedy paths before comparing warmed query rates."""

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path
from statistics import mean, median

from .audit import require
from .history import sha


def timing(case):
    """Compute visible-token rates from the cumulative prediction timestamps."""
    steps = case["steps"]
    times = [step["elapsed"] for step in steps]
    visible = sum(not step["stop"] for step in steps)
    require(visible == case["visible_tokens"], "Wrong visible count")
    require(
        times
        and all(math.isfinite(t) and t > 0 for t in times)
        and all(a < b for a, b in pairwise(times))
        and times[-1] <= case["seconds"]
        and math.isfinite(case["seconds"]),
        "Invalid elapsed time",
    )
    first = times[0]
    decode = (visible - 1) / (times[visible - 1] - first) if visible > 1 else None
    total = visible / case["seconds"]
    require(
        first == case["first_seconds"]
        and decode == case["decode_visible_per_s"]
        and total == case["overall_visible_per_s"],
        "Timing mismatch",
    )
    return first, decode, total


def summarize(source, sample, *, show_differences=False):
    """Check every step by default. Only compare tensors at shared prefixes."""
    original = json.loads(source)
    require(sample["prompts_sha256"] == sha(source), "Wrong prompt file")
    for key in ("prefix", "checkpoint_sha256"):
        require(sample[key] == original[key], "Wrong checkpoint")
    if sample.get("engine") == "omlx":
        require(
            sample.get("expert_format") == ["U32", "BF16", "BF16"],
            "Unverified expert precision",
        )
    require(sample["rounds"] and original["results"], "Empty test")
    for key in ("peak_process_bytes", "peak_resident_bytes", "peak_mlx_bytes"):
        require(isinstance(sample[key], int) and sample[key] > 0, "Missing memory peak")
    reports = []
    for part in sample["rounds"]:
        rows = part["results"]
        require(len(rows) == len(original["results"]), "Missing question")
        observations = []
        count = ids = identical = shared_inputs = 0
        for got, ref in zip(rows, original["results"], strict=True):
            require(got["prompt"] == ref["prompt"], "Question changed")
            if not show_differences:
                require(got["answer"] == ref["answer"], "Answer changed")
            require(len(got["steps"]) == len(ref["steps"]), "Prediction count changed")
            count += len(got["steps"])
            common = True
            for a, b in zip(got["steps"], ref["steps"], strict=True):
                require(
                    a["offset"] == b["offset"] and a["stop"] == b["stop"],
                    "Different boundaries",
                )
                if not common:
                    continue
                shared_inputs += 1
                common = a["token"] == b["token"]
                ids += int(common)
                same = (
                    common
                    and a["hidden_sha256"] == b["hidden_sha256"]
                    and a["logits_sha256"] == b["logits_sha256"]
                )
                identical += int(same)
                if not show_differences:
                    require(same, "Prediction changed")
            observations.append(timing(got))
        gpu = part["device_busy_percent"]
        require(
            all(isinstance(p, int) and 0 <= p <= 100 for p in gpu),
            "Invalid GPU activity",
        )
        rates = [x[1] for x in observations if x[1] is not None]
        reports.append(
            {
                "steps": count,
                "shared_inputs": shared_inputs,
                "matching_ids": ids,
                "bit_exact": identical,
                "first_s": median(x[0] for x in observations),
                "decode_tok_s": median(rates) if rates else None,
                "overall_tok_s": median(x[2] for x in observations),
                "device_busy_percent": mean(gpu) if gpu else None,
                "samples": len(gpu),
                "disk_read_gb": part["disk_read_bytes"] / 1e9,
            }
        )
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompts", type=Path)
    p.add_argument("measurements", nargs="+", type=Path)
    p.add_argument(
        "--show-differences",
        action="store_true",
        help="Report divergent greedy paths and compare only shared input prefixes",
    )
    args = p.parse_args()
    source = args.prompts.read_bytes()
    for path in args.measurements:
        report = json.loads(path.read_bytes())
        stats = summarize(source, report, show_differences=args.show_differences)
        print(
            report["engine"],
            report["prefix"],
            "peak GB",
            round(report["peak_process_bytes"] / 1e9, 3),
        )
        for i, row in enumerate(stats, 1):
            print(
                i, {k: round(v, 3) if v is not None else None for k, v in row.items()}
            )


if __name__ == "__main__":
    main()
