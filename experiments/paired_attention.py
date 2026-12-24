"""Time two 512-row attention calls vs one 1,024-row call on identical BF16 inputs."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from dense_heads import GROUP, group_attention
from dense_reference import BLOCK, digest, raw
from unified_head import UnifiedHead


def trial(n):
    """Time attention only. No cross-token changes in projection shapes are tested."""
    mx.set_cache_limit(8 << 20)
    mx.random.seed(96531)
    if n < BLOCK or n % BLOCK:
        raise ValueError("Use a whole number of projection tiles")
    end = n + 2 * BLOCK
    head = UnifiedHead(end)
    # Install nonzero random history in bounded tiles. Reuse exactly these
    # arrays and strides between the two execution orders.
    for buf in head.buffers:
        for start in range(0, end, 16384):
            stop = min(start + 16384, end)
            x = mx.random.normal((stop - start, 128)).astype(mx.bfloat16)
            buf[start * 256 : stop * 256] = raw(x).tobytes()
    k, v = [x.view(mx.bfloat16) for x in head.arrays]
    q1, q2 = [
        mx.random.normal((1, GROUP, BLOCK, 128)).astype(mx.bfloat16) for _ in range(2)
    ]
    mx.eval(q1, q2, k, v)
    scale = 128**-0.5

    def call(pair):
        mx.synchronize()
        start = perf_counter()
        if pair:
            both = group_attention(mx.concatenate([q1, q2], axis=2), k, v, scale)
            mx.eval(both)
            mx.synchronize()
            seconds = perf_counter() - start
            return seconds, raw(both).copy()
        first = group_attention(q1, k[:, :, : n + BLOCK], v[:, :, : n + BLOCK], scale)
        mx.eval(first)
        mx.synchronize()
        last = group_attention(q2, k, v, scale)
        mx.eval(last)
        mx.synchronize()
        seconds = perf_counter() - start
        return seconds, np.concatenate([raw(first), raw(last)], axis=2)

    _, expected = call(False)
    if not np.all(np.isfinite((expected.astype(np.uint32) << 16).view(np.float32))):
        raise ValueError("Non-finite baseline")
    tests = []
    for pair in [True] + [False, True, True, False] * 3:
        elapsed, observed = call(pair)
        tests.append(
            {
                "paired": pair,
                "seconds": elapsed,
                "mismatches": int(np.count_nonzero(expected != observed)),
            }
        )
    # Change only V beyond the first half. Earlier causal outputs must stay fixed.
    mx.synchronize()
    head.buffers[1][(n + BLOCK) * 256 :] = raw(
        mx.full((BLOCK, 128), 128, dtype=mx.bfloat16)
    ).tobytes()
    _, control = call(True)
    _, serial = call(False)
    different = control != expected
    times = [
        median(t["seconds"] for t in tests[1:] if t["paired"] == choice)
        for choice in (False, True)
    ]
    return {
        "prefix": n,
        "mlx": mx.__version__,
        "seed": 96531,
        "script": digest(Path(__file__)),
        "values_per_call": int(expected.size),
        "warmup": tests[0],
        "measurements": tests[1:],
        "serial_median_s": times[0],
        "paired_median_s": times[1],
        "changed_first": int(np.count_nonzero(different[:, :, :BLOCK])),
        "changed_second": int(np.count_nonzero(different[:, :, BLOCK:])),
        "control_mismatch": int(np.count_nonzero(control != serial)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefix", type=int, choices=[2048, 786432], default=2048)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = trial(args.prefix)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report)
