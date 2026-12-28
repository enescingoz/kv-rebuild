"""CPU audit for the rewind reports. No model runtime required."""

import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "runs/qwen4/524288/chat"
REFERENCES = {
    "coding": "paired/coding-reference.json",
    "handover": "reference.json",
    "correction": "correction/reference.json",
}
# Thirty FP32 matrices, three BF16 convolution rows per layer, and the
# additional nine-row PLE window and two int64 IDs at layer 1.
STATE_BYTES = 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2) + 9 * 8192 * 2 + 2 * 8


def prediction_hash(steps):
    rows = [
        [s[k] for k in ("offset", "token", "stop", "hidden_sha256", "logits_sha256")]
        for s in steps
    ]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def payload(n, width):
    return {
        "anchor": STATE_BYTES,
        "x": 30 * 2048 * 2 * n,
        "ple": 8192 * 2 * n,
        "ids": (width + 1) * 4,
        "k": 10 * 2 * 256 * 2 * width,
        "v": 10 * 2 * 256 * 2 * width,
        "index": 10 * 128 * 2 * width,
        "pool": 10 * 128 * 2 * (width // 4),
    }


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def audit(report):
    case = report["case"]
    ref_bytes = (ROOT / REFERENCES[case]).read_bytes()
    ref = json.loads(ref_bytes)
    keys = ("prefix", "revision", "prefix_sha256", "model")
    _check(all(report[k] == ref[k] for k in keys), "Wrong prefix or model")
    _check(
        report["reference_sha256"] == hashlib.sha256(ref_bytes).hexdigest(),
        "Different full-cache reference",
    )
    longest = max(
        range(len(ref["results"])), key=lambda j: len(ref["results"][j]["steps"])
    )
    steps = ref["results"][longest]["steps"]
    n = len(steps) - 1
    _check(
        report["turn"] == longest
        and report["anchor"] == steps[0]["offset"]
        and report["steps"] == n,
        "Wrong recorded turn",
    )
    _check(
        report["mlx"] == "0.32.5" and report["architecture"] == "applegpu_g17g",
        "Wrong runtime",
    )
    data = payload(n, steps[-1]["offset"] - ref["prefix"])
    _check(
        report["payload_bytes"] == data
        and 0 < report["tape_bytes"] - sum(data.values()) < 65536,
        "Wrong payload accounting",
    )
    _check(report["state_tensors_matched"] == 102 * (n + 1), "Missing state checks")
    _check(
        0 < report["ordinary_batch_changed_recurrent_tensors"] <= 60,
        "Missing ordinary batching control",
    )
    counts = [min(n - j, 8 if j in (0, n // 2, n - 8) else 1) for j in range(n)]
    _check(
        report["predictions_matched_by_cut"] == counts, "Missing continuation checks"
    )
    expected = [
        step for j, count in enumerate(counts) for step in steps[j + 1 : j + 1 + count]
    ]
    _check(
        prediction_hash(expected) == report["checked_predictions_sha256"],
        "Wrong prediction digest",
    )
    branch = report["alternate_branch"]
    _check(
        branch["cut"] == n // 2
        and branch["input"] != steps[n // 2]["token"]
        and 0 <= branch["input"] < 248320
        and 1 <= branch["count"] <= 8
        and branch["saved_replay_sha256"] == branch["restored_sha256"]
        and branch["changed_logits"] is True
        and branch["tensors_matched"] == 102,
        "Invalid branch control",
    )
    for s in [
        report["checkpoint_sha256"],
        report["state_hashes_sha256"],
        report["tape_sha256"],
        branch["restored_sha256"],
    ]:
        _check(len(s) == 64 and len(bytes.fromhex(s)) == 32, "Invalid checksum")
    baseline = report["baseline"]
    _check(
        baseline["steps"] == n
        and baseline["expert_file_bytes"] > 0
        and baseline["kv_file_bytes"] > 0,
        "Missing catch-up control",
    )
    costs = report["endpoint_seconds"]
    _check(
        set(costs) == {str(j) for j in (32, 64, min(128, n), n)}
        and all(len(r) == 3 for r in costs.values()),
        "Missing repeated timings",
    )
    timings = report["restore_seconds_by_cut"]
    _check(len(timings) == n + 1, "Missing position timing")
    for t in [
        *timings,
        *(t for row in costs.values() for t in row),
        report["save_seconds"],
        report["open_seconds"],
        baseline["seconds"],
        report["record_peak_bytes"],
        report["verify_peak_bytes"],
    ]:
        _check(
            type(t) in (int, float) and math.isfinite(t) and t > 0,
            "Invalid measurement",
        )
    # Both alternatives share exactly the same sparse slice and pending IDs.
    shared = sum(data[k] for k in ("k", "v", "index", "pool", "ids"))
    t = statistics.median(costs[str(n)])
    return {
        "case": case,
        "cuts": n + 1,
        "distinct_next": n,
        "prediction_checks": len(expected),
        "branch_checks": branch["count"],
        "restore_ms": round(t * 1000, 2),
        "serial_seconds": round(baseline["seconds"], 3),
        "serial_over_restore": round(baseline["seconds"] / t, 1),
        "full_snapshots_over_tape": round(
            ((n + 1) * STATE_BYTES + shared) / report["tape_bytes"], 2
        ),
        "tape_mb": round(report["tape_bytes"] / 1e6, 2),
    }


def _bound(report, extra):
    for field in ("case", "tape_sha256", "state_hashes_sha256", "steps"):
        _check(report[field] == extra[field], "Control belongs to a different run")


def _positive(t):
    return type(t) in (int, float) and math.isfinite(t) and t > 0


def audit_controls(report, control):
    summary = audit(report)
    _bound(report, control)
    n = report["steps"]
    ref = json.loads((ROOT / REFERENCES[report["case"]]).read_bytes())
    last = ref["results"][report["turn"]]["steps"][-1]
    _check(_positive(control["process_peak_bytes"]), "No peak measurement")
    for stride in (1, 32):
        row = control[f"known_{stride}"]
        changed = row["changed_tensors"]
        _check(
            row["chunk"] == stride
            and changed == sorted(set(changed))
            and all(type(i) is int and 0 <= i < 102 for i in changed)
            and len(bytes.fromhex(row["hidden_sha256"])) == 32,
            "Bad tensor comparison",
        )
        if stride == 1:
            _check(
                not changed and last["hidden_sha256"] == row["hidden_sha256"],
                "Sequential replay mismatch",
            )
        _check(
            _positive(row["expert_file_bytes"]) and _positive(row["kv_file_bytes"]),
            "Bad forced replay reads",
        )
        times = row["checkpoints"]
        values = [times[str(k)] for k in sorted({min(i, n) for i in (32, 64, 128, n)})]
        _check(
            len(times) == len(values)
            and all(_positive(t) for t in values)
            and _positive(row["seconds"])
            and values[-1] <= row["seconds"]
            and sorted(set(values)) == values,
            "Bad forced replay duration",
        )
    serial = control["known_1"]["seconds"]
    restore = statistics.median(report["endpoint_seconds"][str(n)])
    summary.update(
        known_seconds=round(serial, 3),
        known_over_restore=round(serial / restore, 1),
        batch32_seconds=round(control["known_32"]["seconds"], 3),
        batch32_changed=len(control["known_32"]["changed_tensors"]),
    )
    return summary


def audit_layouts(report, layout):
    audit(report)
    _bound(report, layout)
    n = report["steps"]
    sizes = layout["log_bytes"]
    _check(
        sizes
        == {
            "layer_inputs": 30 * 2048 * 2 * n,
            "preconv": 30 * (8192 + 32 + 32) * 2 * n,
            "kernel_inputs": 30 * (2048 * 2 + 4096 * 2 + 32 * 4 + 32 * 2) * n,
            "final_windows": 30 * 3 * 8192 * 2,
        },
        "Invalid log sizes",
    )
    _check(
        layout["tensors_per_check"] == 60
        and layout["preconv_cuts_checked"] == n
        and layout["endpoint_checks_per_layout"] == 7,
        "Missing log checks",
    )
    _check(
        layout["weight_bytes"] == 30 * 18030720
        and _positive(layout["weight_seconds"])
        and _positive(layout["process_peak_bytes"]),
        "Invalid layout resources",
    )
    times = layout["times"]
    _check(
        set(times) == {"projected", "inputs", "preconv"}
        and all(
            len(ts) == 6 and all(_positive(t) for t in ts) for ts in times.values()
        ),
        "Missing recovery timings",
    )
    other = sum(report["payload_bytes"].values()) - sizes["layer_inputs"]
    return {
        "case": report["case"],
        "median_ms": {
            key: round(statistics.median(ts) * 1000, 2) for key, ts in times.items()
        },
        "input_log_bytes_per_step": sizes["layer_inputs"] // n,
        "preconv_log_bytes_per_step": sizes["preconv"] // n,
        "projected_log_bytes_per_step": sizes["kernel_inputs"] // n,
        "preconv_payload_over_input": round(
            (other + sizes["preconv"]) / (other + sizes["layer_inputs"]), 3
        ),
    }


def audit_stage(report, stage):
    audit(report)
    _bound(report, stage)
    ref = json.loads((ROOT / REFERENCES[report["case"]]).read_bytes())
    steps = ref["results"][report["turn"]]["steps"]
    cut = report["steps"] // 2
    offset = steps[cut]["offset"]
    width = offset - ref["prefix"]
    size = sum(payload(0, width).values())
    data = stage["extract"]
    _check(
        stage["cut"] == cut
        and stage["tensors_matched"] == 102
        and stage["stored_ids"] == width + 1
        and stage["payload_bytes"] == size
        and data["anchor"] == offset
        and data["weight_bytes"] == 30 * 18030720
        and 0 < data["file_bytes"] - size < 65536,
        "Incorrect extracted state size or offset",
    )
    reply = stage["continuation"]
    _check(
        reply["predictions"] == 8
        and reply["start"] == offset + 1
        and reply["prediction_sha256"] == prediction_hash(steps[cut + 1 : cut + 9]),
        "Wrong extracted predictions",
    )
    times = [data[k] for k in ("open_seconds", "restore_seconds", "save_seconds")]
    _check(
        all(
            _positive(t)
            for t in times
            + [
                data["peak_bytes"],
                reply["peak_bytes"],
                reply["open_and_restore_seconds"],
                reply["generation_seconds"],
            ]
        ),
        "Bad stage measurement",
    )
    return {
        "export_ms": round(sum(times) * 1000, 1),
        "export_peak_mb": round(data["peak_bytes"] / 1e6, 2),
        "export_checks": reply["predictions"],
    }


def audit_index(report, indexed):
    """Bind a second verification pass to the exact same recording and branch."""
    audit(report)
    audit(indexed)
    _bound(report, indexed)
    for name in (
        "alternate_branch",
        "checked_predictions_sha256",
        "state_tensors_matched",
        "tape_bytes",
        "payload_bytes",
        "checkpoint_sha256",
        "reference_sha256",
    ):
        _check(
            report[name] == indexed[name], "Indexed and original verification disagree"
        )
    extra = indexed["correction_index"]
    info = extra["build"]
    n = report["steps"]
    codes = 30 * 8192 * n // 4
    literals = extra["literals_bytes"]
    total = info["index_bytes"]
    _check(
        info["steps"] == n
        and info["tape_sha256"] == report["tape_sha256"]
        and len(info["index_sha256"]) == 64
        and len(bytes.fromhex(info["index_sha256"])) == 32
        and info["weight_bytes"] == 30 * 18030720
        and extra["codes_bytes"] == codes == extra["in_memory_offsets_bytes"]
        and 60 <= literals <= 30 * 8192 * n * 2
        and literals % 2 == 0
        and 0 < total - (codes + literals) < 16384,
        "Invalid correction index or payload",
    )
    _check(
        0 < extra["uncorrected_changed_tensors"] <= 60,
        "No uncorrected predictor control",
    )
    pair = extra["paired_seconds"]
    _check(
        set(pair) == {"inputs", "corrected"}
        and all(
            len(row) == 6 and all(_positive(t) for t in row) for row in pair.values()
        )
        and all(
            _positive(info[key])
            for key in ("peak_bytes", "build_seconds", "open_seconds", "save_seconds")
        )
        and _positive(extra["open_seconds"]),
        "Missing correction index measurements",
    )
    base, fast = (statistics.median(pair[k]) for k in ("inputs", "corrected"))
    return {
        "index_mb": round(total / 1e6, 3),
        "corrected_bytes_per_step": round(
            (report["payload_bytes"]["x"] + codes + literals) / n
        ),
        "paired_inputs_ms": round(1000 * base, 2),
        "paired_corrected_ms": round(1000 * fast, 2),
        "restore_speedup": round(base / fast, 2),
        "uncorrected_changed": extra["uncorrected_changed_tensors"],
    }


def suite(directory):
    path = Path(directory) / "stages.json"
    stages = json.loads(path.read_bytes()) if path.exists() else None
    if stages is not None:
        _check(set(stages) == set(REFERENCES), "Missing extraction reports")
    for case in REFERENCES:
        report, control, layout = (
            json.loads((Path(directory) / f"{case}-{suffix}.json").read_bytes())
            for suffix in ("report", "control", "layout")
        )
        indexed = Path(directory) / f"{case}-indexed.json"
        indexed_summary = (
            audit_index(report, json.loads(indexed.read_bytes()))
            if indexed.exists()
            else {}
        )
        exports = audit_stage(report, stages[case]) if stages is not None else {}
        yield {
            **audit_controls(report, control),
            **audit_layouts(report, layout),
            **exports,
            **indexed_summary,
        }


if __name__ == "__main__":
    import sys

    inputs = sys.argv[1:] or [ROOT.parents[1] / "research" / "rewind"]
    for path in inputs:
        if Path(path).is_file():
            print(json.dumps(audit(json.loads(Path(path).read_bytes()))))
        else:
            for result in suite(path):
                print(json.dumps(result))
