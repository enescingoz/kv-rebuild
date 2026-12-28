"""Compare complete greedy replies. CPU audits need only the Python standard library."""

import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from .edit_cases import CASES, prompt
from .rewind_report import ROOT

REPORT = ROOT.parents[1] / "research" / "code-edits.jsonl"
REUSE = REPORT.with_name("block-reuse.json")
HASHES = (
    "prefix_sha256",
    "input_sha256",
    "prompt_sha256",
    "prediction_sha256",
    "text_sha256",
    "tokens_sha256",
    "cache_sha256",
)
EQUAL = (
    *HASHES,
    "visible",
    "predictions",
    "input_tokens",
    "architecture",
    "mlx",
    "model_revision",
)
MAX_WIDTH = {"serial": 1, "mtp": 2, "lookup": 8, "edit": 8}


def validate(row):
    case = row["case"]
    method = row["method"]
    if case not in CASES or method not in MAX_WIDTH:
        raise ValueError("Unknown test")
    if any(not re.fullmatch(r"[0-9a-f]{64}", row[k]) for k in HASHES):
        raise ValueError("Bad digest")
    ref = json.loads((ROOT / "reference.json").read_bytes())
    if (
        row["prefix"] not in (0, ref["prefix"])
        or row["model_revision"] != ref["revision"]
    ):
        raise ValueError("Unknown model version or prefix")
    expected = (
        ref["prefix_sha256"] if row["prefix"] else hashlib.sha256(b"").hexdigest()
    )
    if (
        row["prefix_sha256"] != expected
        or row["prompt_sha256"] != hashlib.sha256(prompt(case).encode()).hexdigest()
    ):
        raise ValueError("Wrong source or prefix")
    n = row["visible"]
    counts = row["commits_by_length"]
    maximum = MAX_WIDTH[method]
    if (
        len(counts) != 8
        or any(type(v) is not int or v < 0 for v in counts)
        or any(counts[maximum:])
        or sum((i + 1) * v for i, v in enumerate(counts)) != n
        or not 1 < n < 1024
        or row["predictions"] != n + 1
        or not n <= row["evaluated"] <= maximum * sum(counts)
    ):
        raise ValueError("Invalid proposal lengths or prediction count")
    # The prefill produced one visible token. The stop consumes the final
    # target position, so the number committed after prefill equals n.
    first, last, seconds = (
        row["first_seconds"],
        row["last_visible_seconds"],
        row["seconds"],
    )
    if (
        not 0 < first < last <= seconds <= row["wall_seconds"]
        or not math.isfinite(row["wall_seconds"])
        or not math.isclose(row["decode_tok_s"], (n - 1) / (last - first))
        or not math.isclose(row["end_to_end_tok_s"], n / seconds)
    ):
        raise ValueError("Invalid timing")
    # Earlier runs recorded only reads. Absence is distinct from zero writes.
    writes = {"process_write_bytes", "logical_writes"}
    if writes.intersection(row) and (
        not writes.issubset(row)
        or any(type(row[k]) is not int or row[k] < 0 for k in writes)
    ):
        raise ValueError("Invalid process write counters")
    demand = 40 * 8 * 1769472
    expert, kv = row["decode_expert_bytes"], row["decode_kv_bytes"]
    if (
        row["slots"] not in (0, 16, 24, 32)
        or row["input_tokens"] < 1
        or not 0 < row["peak_bytes"]
        or row["process_read_bytes"] < 0
        or not 0 <= expert <= demand * row["evaluated"]
        or expert % 1769472
        or (not row["slots"] and expert < demand * sum(counts))
        or not 0 <= kv <= 10 * 512 * 8192 * row["evaluated"]
        or kv % 8192
        or bool(kv) != bool(row["prefix"])
    ):
        raise ValueError("Invalid reads or process peak")
    fields = {"kv_slots", "tile", "kv_reused_bytes"}
    if fields.intersection(row):
        if not fields.issubset(row) or any(type(row[k]) is not int for k in fields):
            raise ValueError("Incomplete block reuse record")
        slots, tile, hits = row["kv_slots"], row["tile"], row["kv_reused_bytes"]
        if (
            slots not in (0, 1024, 2048, 4096, 6144, 8192)
            or tile not in (0, 64, 128)
            or (tile and case not in ("rename", "validation"))
            or ((tile or slots) and not row["prefix"])
            or (hits and not slots)
            or not 0 <= hits <= kv
            or hits % 8192
        ):
            raise ValueError("Invalid block reuse record")


def audit(rows):
    grouped = defaultdict(list)
    for row in rows:
        validate(row)
        grouped[row["prefix"], row["case"]].append(row)
    if not grouped:
        raise ValueError("No comparisons")
    for key, samples in grouped.items():
        methods = {s["method"] for s in samples}
        if not {"serial", "edit"} <= methods:
            raise ValueError(f"Missing target control for {key}")
        for r in samples[1:]:
            for k in EQUAL:
                if r[k] != samples[0][k]:
                    raise ValueError(f"Different {k} for {key}")
    return grouped


def read(path=REPORT):
    return audit([json.loads(line) for line in Path(path).read_text().splitlines()])


def read_reuse(path=REUSE, reference=REPORT):
    """Check paired trials against prior serial and blocked target runs."""
    controls = read(reference)
    trials = json.loads(Path(path).read_bytes())
    if not isinstance(trials, list) or len(trials) != 8:
        raise ValueError("Expected two rounds of paired block reuse trials")
    grouped = defaultdict(list)
    for r in trials:
        validate(r)
        if (
            r["prefix"] != 524288
            or r["case"] not in ("rename", "validation")
            or r["method"] != "edit"
            or r["slots"] != 0
            or r.get("tile") != 128
            or r.get("kv_slots") not in (0, 6144)
            or "process_write_bytes" not in r
        ):
            raise ValueError("Wrong block reuse trial")
        grouped[r["case"], r["kv_slots"]].append(r)
    deterministic = (
        "decode_expert_bytes",
        "decode_kv_bytes",
        "evaluated",
        "commits_by_length",
    )
    for case in ("rename", "validation"):
        old = controls[524288, case]
        original = next(r for r in old if r["method"] == "edit")
        for slots in (0, 6144):
            pair = grouped[case, slots]
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError("Expected two independent runs for each setting")
            audit([*old, *pair])
            if any(r[k] != original[k] for k in deterministic for r in pair):
                raise ValueError("Different target work across controls")
            if pair[0]["kv_reused_bytes"] != pair[1]["kv_reused_bytes"] or bool(
                pair[0]["kv_reused_bytes"]
            ) != bool(slots):
                raise ValueError("Inconsistent block hit count")
    return grouped


if __name__ == "__main__":
    import sys

    for (prefix, case), samples in read(
        sys.argv[1] if sys.argv[1:] else REPORT
    ).items():
        print(
            f"{prefix:,} prior tokens · {case} · {samples[0]['predictions']} matched predictions"
        )
        for method in MAX_WIDTH:
            rows = [r for r in samples if r["method"] == method]
            if not rows:
                continue
            rates = [r["decode_tok_s"] for r in rows]
            print(
                f"  {method:<8} {len(rows)} run(s) · median {statistics.median(rates):.2f} tok/s · "
                f"{min(rates):.2f}–{max(rates):.2f} · peak {max(r['peak_bytes'] for r in rows) / 1e9:.2f} GB"
            )

    if not sys.argv[1:]:
        for (case, capacity), trials in sorted(read_reuse().items()):
            demand = trials[0]["decode_kv_bytes"]
            hits = trials[0]["kv_reused_bytes"]
            print(
                f"{case} · {capacity:,} slots · {(demand - hits) / 1e9:.2f} GB KV file requests · "
                f"{hits / demand:.1%} reused · {statistics.median(r['decode_tok_s'] for r in trials):.2f} tok/s"
            )
