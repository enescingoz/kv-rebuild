"""Diagnostic only. Change which rotary pairs see an artificial gap in position.

The suffix queries and keys receive the same shift per pair at every layer.
In real arithmetic their internal phase differences are unchanged. This is a
different function from ordinary Qwen on the distant prefix.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from check_seek import N, save_progress
from dense_reference import BLOCK, CONTEXT, digest, measure
from full_reference import init_cache, pass_rows
from gap_quality import HISTORY, OFFSETS, Shifted, inputs
from native import DEFAULT_MODEL, LAYERS
from position_quality import metrics
from staged_dense import decoder, head
from streamed_reference import FullWidthBuffer

BANDS = {"slow": (40, 64), "fast": (0, 24), "none": (0, 0), "all": (0, 64)}


class BandShift:
    def __init__(self, rope, band):
        self.rope = rope
        a, b = BANDS[band]
        # Qwen2 uses non-traditional RoPE. Pair i rotates i with i + 64.
        self.mask = mx.array([a <= i < b for i in range(64)] * 2)
        self.calls = 0

    def __call__(self, x, *, offset):
        if x.shape[-1] != 128 or offset < HISTORY:
            raise ValueError("Invalid rotary dimension or position")
        self.calls += 1
        return mx.where(
            self.mask, self.rope(x, offset=HISTORY), self.rope(x, offset=offset)
        )


def run(a):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise ValueError("Expected Metal")
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    ref = json.loads(a.gap.read_bytes())
    store, native, _, test = inputs(a)
    if (
        ref["script"] != digest(Path(__file__).with_name("gap_quality.py"))
        or ref["sha256"]
        != {k: digest(getattr(a, k)) for k in ("native", "build", "quality")}
        or a.position not in ref["positions"]
        or HISTORY not in ref["positions"]
        or a.position <= HISTORY
        or json.loads((a.model / "config.json").read_bytes()).get(
            "rope_traditional", False
        )
    ):
        raise ValueError(
            "Expected the matching gap control and nontraditional Qwen2 RoPE"
        )
    lookup = {(r["offset"], r["position"], r["history"]): r for r in ref["cases"]}
    cases = [
        (off, band, n)
        for off in OFFSETS
        for band in BANDS
        for n in (0, HISTORY)
        if n or band in ("slow", "fast")
    ]
    out = head(a.model)
    states = [
        out.embed_tokens(mx.array(test[i], dtype=mx.int32)[None]) for i, _, _ in cases
    ]
    mx.eval(states)
    for layer in range(LAYERS):
        block = decoder(a.model, layer)
        original = block.self_attn.rope
        cache = FullWidthBuffer(
            init_cache(layer, CONTEXT, CONTEXT, store, native["layer_sha256"])
        )
        cache.trim(CONTEXT - HISTORY)
        for j, (_, band, n) in enumerate(cases):
            shifted = BandShift(original, band)
            block.self_attn.rope = shifted
            fork = Shifted(cache if n else None, a.position)
            batch = [states[j]]
            pass_rows(block, fork, batch)
            if (
                shifted.calls != 2
                or not fork.used
                or (n and cache.trim(BLOCK) != BLOCK)
                or cache.offset != HISTORY
            ):
                raise ValueError("Expected independent Q and K shifts")
            states[j] = batch[0]
        del block, cache, original, shifted, fork
        if (layer + 1) % 7 == 0:
            print(layer + 1, round(perf_counter() - start, 2), flush=True)
    if (
        store.packed_read != store.packed_bytes
        or store.bytes_read != native["identity"]["kv_bytes"]
    ):
        raise ValueError("Historical KV load count")
    results = []
    for (off, band, n), x in zip(cases, states, strict=True):
        h = out.norm(x)
        score = metrics(out.embed_tokens.as_linear, h, test[off].tolist())
        signature = measure(out, h)
        if band in ("all", "none"):
            control = lookup[off, HISTORY if band == "all" else a.position, n]
            if control["scores"] != signature or control["quality"] != score:
                raise ValueError("Incorrect endpoint control")
        results.append(
            {
                "offset": off,
                "history": n,
                "band": band,
                "scores": signature,
                "quality": score,
            }
        )
    return {
        "gap_sha256": digest(a.gap),
        "script": digest(Path(__file__)),
        "position": a.position,
        "layers": LAYERS,
        "bands": BANDS,
        "cases": results,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "elapsed_s": perf_counter() - start,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("native", "quality", "build", "directory", "gap", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--position", type=int, default=N - BLOCK)
    p.add_argument("--extrapolate", action="store_true", required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Use a fresh output")
    report = run(a)
    save_progress(a.out, report)
    print(len(report["cases"]), report["elapsed_s"])
