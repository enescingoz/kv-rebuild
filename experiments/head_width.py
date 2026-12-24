"""Compare two six-query groups with a single twelve-query BF16 attention call."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from dense_archive import HEAD_DIM, HEADS
from dense_heads import GROUP, group_attention
from dense_reference import BLOCK, digest, raw

SEED = 940631
SCALE = HEAD_DIM**-0.5


def trial(n, repeats=3):
    if not BLOCK <= n <= 4194304 or n % BLOCK or repeats < 1:
        raise ValueError("Use complete 512-row tiles and at least one ABBA repeat")
    mx.set_cache_limit(8 << 20)
    mx.random.seed(SEED)
    shape = (1, HEADS, n, HEAD_DIM)
    backing = [mx.zeros(shape, dtype=mx.uint16) for _ in range(2)]
    mx.eval(backing)
    for a in backing:
        dst = memoryview(a).cast("B")
        for start in range(0, HEADS * n, 16384):
            end = min(HEADS * n, start + 16384)
            tile = mx.random.normal((end - start, HEAD_DIM)).astype(mx.bfloat16)
            dst[start * HEAD_DIM * 2 : end * HEAD_DIM * 2] = raw(tile).tobytes()
    k, v = [a.view(mx.bfloat16) for a in backing]
    q = mx.random.normal((1, HEADS * GROUP, BLOCK, HEAD_DIM)).astype(mx.bfloat16)
    mx.eval(q, k, v)
    groups = [
        (q[:, i * GROUP : (i + 1) * GROUP], k[:, i : i + 1], v[:, i : i + 1])
        for i in range(HEADS)
    ]
    mx.eval(*[a for g in groups for a in g])

    def compute(wide):
        mx.synchronize()
        start = perf_counter()
        if wide:
            states = [
                mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=SCALE, mask="causal"
                )
            ]
            mx.eval(states)
        else:
            states = []
            for queries, keys, values in groups:
                states.append(group_attention(queries, keys, values, SCALE))
                mx.eval(states[-1])
                mx.synchronize()
        mx.synchronize()
        elapsed = perf_counter() - start
        return elapsed, np.concatenate([raw(x) for x in states], axis=1)

    _, base = compute(False)
    if not np.all(np.isfinite((base.astype(np.uint32) << 16).view(np.float32))):
        raise ValueError("Non-finite baseline")
    measured = []
    for wide in [True] + [False, True, True, False] * repeats:
        duration, actual = compute(wide)
        measured.append(
            {
                "wide": wide,
                "seconds": duration,
                "mismatches": int(np.count_nonzero(actual != base)),
            }
        )
        print(len(measured), wide, round(duration, 4), flush=True)
    # Only the last half of head 2's values changes. The earlier queries and
    # all of head 1 must remain unchanged because of causality and grouping.
    late = BLOCK // 2
    length = late * HEAD_DIM * 2
    memoryview(backing[1]).cast("B")[-length:] = raw(
        mx.full((late, HEAD_DIM), 128, dtype=mx.bfloat16)
    ).tobytes()
    _, alt = compute(True)
    _, split = compute(False)
    changed = alt != base
    unaffected = int(changed[:, :GROUP].sum() + changed[:, GROUP:, :-late].sum())
    affected = int(changed[:, GROUP:, -late:].sum())
    unpaired = int(np.count_nonzero(alt != split))
    medians = [
        median(x["seconds"] for x in measured[1:] if x["wide"] == flag)
        for flag in (False, True)
    ]
    return {
        "context_including_tile": n,
        "width": BLOCK,
        "mlx": mx.__version__,
        "script": digest(Path(__file__)),
        "seed": SEED,
        "kv_bytes": 2 * HEADS * n * HEAD_DIM * 2,
        "values_per_call": int(base.size),
        "warmup": measured[0],
        "measurements": measured[1:],
        "split_median_s": medians[0],
        "wide_median_s": medians[1],
        "ratio": medians[0] / medians[1],
        "changed_outside_target": unaffected,
        "changed_inside_target": affected,
        "control_mismatches": unpaired,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "passed": bool(
            not any(t["mismatches"] for t in measured)
            and not unaffected
            and affected
            and not unpaired
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Output exists")
    result = trial(a.tokens)
    with a.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    if not result["passed"]:
        raise SystemExit("Value disagreement")
