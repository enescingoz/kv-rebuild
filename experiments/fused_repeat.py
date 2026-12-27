"""Measure two live repeats with and without proposals in the same process."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from decode_reference import RUNS
from dense_reference import digest
from experiment import encode
from footprint import peak_bytes
from fused_resident import FusedReader
from kv_benchmark import FIRST, LAST, SPEED


def signature(row):
    return sha256(
        json.dumps([row["ids"], row["logits"]], separators=(",", ":")).encode()
    ).hexdigest()


def summarize(run, reference):
    n = run["tokens"]
    if n != reference["tokens"] or reference["mode"] != "stock":
        raise ValueError("Wrong control")
    rows = []
    for r in run["timings"]:
        if r["ids"] != reference["ids"] or r["logits"] != reference["logits"]:
            raise ValueError("Repeat differs from control")
        times = np.diff([r["first_s"]] + [t for _, _, t in r["rounds"]])
        rows.append(
            {key: r[key] for key in ("depth", "first_s", "seconds", "decode_tps")}
            | {
                "rounds": len(times),
                "verified_ids": len(r["ids"]),
                "result_sha256": signature(r),
                "p95_gap_s": float(np.percentile(times, 95)),
                "longest_gap_s": max(times).item(),
            }
        )
    return {
        "tokens": n,
        "packed_layers": 28 if n == FIRST else 20,
        "setup_s": run["setup"],
        "peak_bytes": run["peak"],
        "trials": rows,
    }


def repeat(root, n):
    mx.set_cache_limit(8 << 20)
    t = perf_counter()
    reader = FusedReader(root, 28 if n == FIRST else 20)
    elapsed = perf_counter() - t
    if reader.archive.size != n:
        raise ValueError("Wrong session length")
    rows = []
    for depth in (0, 5, 5, 0) if n == FIRST else (5, 0, 0, 5):
        result = reader.generate(encode(reader.tok, SPEED), 256, depth, audit=True)
        print(n, depth, result["decode_tps"], peak_bytes(), flush=True)
        rows.append(result)
    report = {"tokens": n, "timings": rows, "peak": peak_bytes(), "setup": elapsed}
    src = RUNS / f"reader/parity-stock-{n}.json"
    stock = json.loads(src.read_bytes())
    if stock["manifest_sha256"] != digest(root / "manifest.json"):
        raise ValueError("Wrong archive")
    return summarize(report, stock)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("tokens", type=int, choices=[FIRST, LAST])
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    r = repeat(a.directory, a.tokens)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        json.dump(r, f, indent=2, allow_nan=False)
        f.write("\n")
