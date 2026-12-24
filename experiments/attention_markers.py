"""Check causal attention against known outputs, independently of a second MLX path."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from attention_widths import compare, direct
from check_seek import N
from dense_heads import GROUP, group_attention
from dense_reference import BLOCK, digest, raw
from full_reference import init_cache
from streamed_reference import FullWidthBuffer

WIDTHS = (1, 5, 6, 7, 8, 9, 512)
DIM = 128


def bf16(x):
    """Small integers used by the fixture are exactly representable."""
    return np.float32(x).view(np.uint32) >> np.uint32(16)


def markers(n, width, phase):
    if n < 2048 or not 1 <= width <= BLOCK or phase not in (0, 1, 2):
        raise ValueError("Invalid prefix or branch")
    # The second physical head starts after n+512 rows. For n=4M
    # the first row in that head above the signed byte limit is n-512.
    if phase == 2:
        return [0, 2, n // 2 - 1, n // 2, n - BLOCK - 1, n - 1]
    if phase == 0:
        return [0, n // 2 - 1, n // 2, n - BLOCK - 1, n - BLOCK, n - BLOCK + 1]
    return [1, n // 2 + 1, n - 3, n - 2, n - 1, 0]


def probe(cache, n, width, phase, *, unmasked=False):
    """Each of six channels selects one historical row. Retarget some later."""
    positions = markers(n, width, phase)
    end = n + width
    # For phase 1 only, make one stronger key visible at each transition.
    switches = {0: 0, 1: 1, 2: width // 2, 3: width - 1} if phase else {}
    paired = [n - 2, n // 2 + 5, 3, n - 4, n - BLOCK, n + width // 2]
    mx.synchronize()
    k, v = [
        np.frombuffer(b, dtype="<u2").reshape(2, n + BLOCK, DIM) for b in cache.views
    ]
    q = np.zeros((1, 2 * GROUP, width, DIM), dtype=np.float32)
    expected = np.zeros(q.shape, dtype="<u2")
    touched = set()
    for h in (0, 1):
        for i, row in enumerate(positions):
            channel = h * GROUP + i
            q[0, channel, :, i] = 64
            k[h, row, i] = bf16(64)
            touched.add(row)
            if phase == 2:
                # Two equal maxima produce a known average. The sixth partner
                # becomes visible halfway through the causal suffix.
                other = paired[i]
                touched.add(other)
                k[h, other, i] = bf16(64)
                first = 1 + (np.arange(DIM) + i * 11 + h * 17) % 121
                second = first + 4
                v[h, row, :] = bf16(first)
                v[h, other, :] = bf16(second)
                expected[0, channel, :, :] = bf16(first)
                expected[0, channel, max(0, other - n) :, :] = bf16(first + 2)
                continue
            value = 1 + 32 * h + i
            v[h, row, 0] = bf16(value)
            expected[0, channel, :, 0] = bf16(value)
            if i in switches and switches[i] < width:
                j = switches[i]
                k[h, n + j, i] = bf16(96)
                # All channels switching to the same row must read the same value.
                v[h, n + j, 0] = bf16(80 + 32 * h + j % 31)
                expected[0, channel, j:, 0] = bf16(80 + 32 * h + j % 31)
                touched.add(n + j)
    q = mx.array(q).astype(mx.bfloat16)
    keys, values = cache.keys[:, :, :end], cache.values[:, :, :end]
    if unmasked:
        tests = {
            "mask_disabled": mx.fast.scaled_dot_product_attention(
                q, keys, values, scale=DIM**-0.5
            )
        }
    else:
        tests = {
            "wide": direct(q, keys, values, DIM**-0.5),
            "split": compare(q, keys, values, group_attention),
        }
    errors = {}
    for name, result in tests.items():
        if result.shape != expected.shape or not mx.all(mx.isfinite(result)).item():
            raise ValueError("Invalid attention output")
        errors[name] = int(np.count_nonzero(raw(result) != expected))
    mx.synchronize()
    for row in touched:
        k[:, row, :] = 0
        v[:, row, :] = 0
    return {
        "width": width,
        "phase": phase,
        "positions": positions,
        "values_per_path": int(expected.size),
        "nonzero_per_path": int(np.count_nonzero(expected)),
        "unequal": errors,
    }


def run(n):
    if (
        n not in (2048, N)
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        raise ValueError("Use Metal and a supported prefix")
    mx.set_cache_limit(8 << 20)
    start = perf_counter()
    cache = FullWidthBuffer(init_cache(0, n, 0, None, None))
    control = probe(cache, n, 8, 1, unmasked=True)
    if control["unequal"]["mask_disabled"] != 2 * (1 + 4 + 7):
        raise ValueError("Failed to detect the intentionally unmasked suffix")
    cases = []
    for width in WIDTHS:
        for phase in range(3 if width in (1, 6) else 2):
            result = probe(cache, n, width, phase)
            cases.append(result)
            print(width, phase, result["unequal"], flush=True)
    return {
        "tokens": n,
        "mlx": mx.__version__,
        "dtype": "bfloat16",
        "capacity": n + BLOCK,
        "cache_bytes": sum(len(x) for x in cache.views),
        "script": digest(Path(__file__)),
        "control": control,
        "cases": cases,
        "passed": not any(sum(c["unequal"].values()) for c in cases),
        "seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, choices=(2048, N), default=2048)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x") as f:
        result = run(args.tokens)
        json.dump(result, f, indent=2)
        f.write("\n")
    if not result["passed"]:
        raise SystemExit("Marker mismatch")
