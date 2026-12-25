"""Measure attention across 512-row projection boundaries on real Qwen inputs."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from dense_archive import HEAD_DIM, HEADS
from dense_heads import GROUP, group_attention, project
from dense_reference import BLOCK, CONTEXT, digest, identity, prepare, raw
from full_reference import settings
from native import DEFAULT_MODEL
from prefix_audit import control_hashes
from staged_dense import decoder, head
from unified_head import UnifiedHead

ROWS = 5 * BLOCK
OTHER = 640
SMALL = 320
STRIDE = HEAD_DIM * 2


def geometry(n, width):
    if n < ROWS or n % BLOCK or width not in (BLOCK, OTHER, SMALL):
        raise ValueError("Need five complete 512-row blocks or more")
    for lo in range(0, ROWS, width):
        hi = lo + width
        yield lo, hi, n - ROWS + hi


def make_inputs(path, ids):
    """Preserve the original prefill projection shape and absolute positions."""
    embed = head(path).embed_tokens
    layer = decoder(path, 0)
    heads = [UnifiedHead(len(ids)) for _ in range(HEADS)]
    queries = []
    for i, row in enumerate(ids.reshape(-1, BLOCK)):
        start = i * BLOCK
        cache = SimpleNamespace(offset=start, tail=None)
        q = project(layer, embed(mx.array(row, dtype=mx.int32)[None]), cache)
        if start >= len(ids) - ROWS:
            queries.append(q)
        for h, scratch in enumerate(heads):
            for buf, arr in zip(scratch.buffers, cache.tail, strict=True):
                buf[start * STRIDE : cache.offset * STRIDE] = raw(
                    arr[:, h : h + 1]
                ).tobytes()
    return queries, heads, layer.self_attn.scale


def signatures(heads):
    checks = [sha256(), sha256()]
    for scratch in heads:
        for check, buf in zip(checks, scratch.buffers, strict=True):
            check.update(buf)
    return [c.hexdigest() for c in checks]


def compare(qs, scratch, scale, repeats, alternative=OTHER):
    k, v = [x.view(mx.bfloat16) for x in scratch.arrays]
    mx.eval(qs, k, v)
    n = k.shape[2]

    def call(width):
        # Include joining the queries and all synchronizations in the timing.
        mx.synchronize()
        start = perf_counter()
        joined = mx.concatenate(qs, axis=2) if width != BLOCK else None
        outputs = []
        for lo, hi, end in geometry(n, width):
            q = qs[lo // BLOCK] if joined is None else joined[:, :, lo:hi]
            y = group_attention(q, k[:, :, :end], v[:, :, :end], scale)
            mx.eval(y)
            mx.synchronize()
            outputs.append(y)
        elapsed = perf_counter() - start
        return elapsed, np.concatenate([raw(y) for y in outputs], axis=2)

    _, baseline = call(BLOCK)
    _, warm = call(alternative)
    if not np.isfinite((baseline.astype(np.uint32) << 16).view(np.float32)).all():
        raise ValueError("Nonfinite reference")
    timings = []
    for width in (BLOCK, alternative, alternative, BLOCK) * repeats:
        seconds, results = call(width)
        timings.append(
            {
                "width": width,
                "seconds": seconds,
                "unequal": int((baseline != results).sum()),
            }
        )
    # Change V inside both tile shapes and check for leakage to earlier rows.
    cutoff = 2 * BLOCK + 17
    replacement = mx.full((ROWS - cutoff, HEAD_DIM), 128, dtype=mx.bfloat16)
    scratch.buffers[1][(n - ROWS + cutoff) * STRIDE :] = raw(replacement).tobytes()
    _, control = call(BLOCK)
    _, observed = call(alternative)
    return {
        "values": baseline.size,
        "sha256": sha256(baseline.tobytes()).hexdigest(),
        "warmup_unequal": int((warm != baseline).sum()),
        "trials": timings,
        "changed_from_row": cutoff,
        "prior_changed": int(
            (observed[:, :, :cutoff] != baseline[:, :, :cutoff]).sum()
        ),
        "later_changed": int(
            (observed[:, :, cutoff:] != baseline[:, :, cutoff:]).sum()
        ),
        "perturbed_unequal": int((control != observed).sum()),
    }


def run(a):
    mx.set_cache_limit(8 << 20)
    ref = json.loads(a.control.read_bytes())
    n = ref["identity"]["tokens"]
    if not ROWS <= n <= 1048576 or n % BLOCK or (n > CONTEXT and not a.extrapolate):
        raise ValueError("Expected aligned history and explicit extrapolation")
    tape, ids = prepare(Tokenizer.from_file(str(a.model / "tokenizer.json")), n)
    info = identity(a.model, tape, ids)
    cfg = settings(a.model)
    expected = control_hashes(ref, info, cfg)[0]
    queries, spaces, scale = make_inputs(a.model, ids)
    hashes = signatures(spaces)
    if hashes != expected:
        raise ValueError("Different first-layer K/V")
    print("First layer inputs match", n, flush=True)
    rows = []
    for h, scratch in enumerate(spaces):
        qs = [q[:, h * GROUP : (h + 1) * GROUP] for q in queries]
        rows.append(compare(qs, scratch, scale, a.repeats, a.width))
        print("Measured head", h, flush=True)
    medians = [
        median(t["seconds"] for r in rows for t in r["trials"] if t["width"] == w)
        for w in (BLOCK, a.width)
    ]
    passed = all(
        r["later_changed"] > 0
        and not (r["warmup_unequal"] or r["prior_changed"] or r["perturbed_unequal"])
        and all(t["unequal"] == 0 for t in r["trials"])
        for r in rows
    )
    return {
        "identity": info,
        "context": cfg,
        "extrapolated": n > CONTEXT,
        "control_sha256": digest(a.control),
        "script_sha256": digest(Path(__file__)),
        "layer": 0,
        "kv_sha256": hashes,
        "rows": ROWS,
        "heads": rows,
        "median_s": dict(zip((BLOCK, a.width), medians, strict=True)),
        "speedup": medians[0] / medians[1],
        "passed": passed,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--width", type=int, choices=(SMALL, OTHER), default=OTHER)
    parser.add_argument("--extrapolate", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or not 1 <= args.repeats <= 16:
        parser.error("Choose a fresh output and 1 to 16 ABBA repeats")
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["passed"], report["speedup"], flush=True)
    if not report["passed"]:
        raise SystemExit(1)
