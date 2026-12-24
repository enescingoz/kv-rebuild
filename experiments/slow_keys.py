"""Read a real full-attention prefix with an experimental change to slow RoPE pairs.

This changes predictions. Keep unscaled model outputs as the paired control.
The original disk KV, historical values and suffix projections are untouched.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from check_seek import N, save_progress
from cone import Tape
from dense_reference import BLOCK, CONTEXT, digest, identity, measure
from full_reference import init_cache, pass_rows, settings, tensor_signature
from gap_quality import HISTORY, OFFSETS
from native import DEFAULT_MODEL, LAYERS
from packed_archive import FORMAT, PackedArchive
from position_quality import metrics
from staged_dense import decoder, head
from streamed_reference import FullWidthBuffer

PREFIX = 2 * CONTEXT
FACTOR = 16
START = 40


def phases(n, recent=HISTORY, factor=FACTOR):
    """Positive shift on old keys. Row n-recent-1 shifts by exactly 15/16."""
    if not 0 < recent < n or not 1 <= factor or not np.isfinite(factor):
        raise ValueError("Invalid distance or factor")
    delta = np.arange(n - recent, 0, -1, dtype=np.float64) * (1 - 1 / factor)
    frequency = 1e6 ** (-np.arange(START, 64, dtype=np.float64) / 64)
    theta = delta[:, None] * frequency[None, :]
    return tuple(mx.array(fn(theta).astype(np.float32)) for fn in (np.cos, np.sin))


def rotate(keys, shift):
    """Return new BF16 keys in separate storage. Never mutate the input."""
    c, s = shift
    stop = c.shape[0]
    if (
        keys.shape != (1, 2, keys.shape[2], 128)
        or keys.dtype != mx.bfloat16
        or not 0 < stop < keys.shape[2]
        or c.shape != s.shape
        or c.shape[1] != 64 - START
    ):
        raise ValueError("Invalid geometry")
    old = keys[:, :, :stop]
    x = old[..., START:64].astype(mx.float32)
    y = old[..., 64 + START :].astype(mx.float32)
    rows = mx.concatenate(
        [
            old[..., :START],
            (c * x - s * y).astype(mx.bfloat16),
            old[..., 64 : 64 + START],
            (s * x + c * y).astype(mx.bfloat16),
        ],
        axis=-1,
    )
    return mx.concatenate([rows, keys[:, :, stop:]], axis=2)


def load(a):
    native = json.loads(a.audit.read_bytes())
    build = json.loads(a.build.read_bytes())
    ref = json.loads(a.quality.read_bytes())
    manifest = json.loads((a.directory / "packed.json").read_bytes())
    tape = Tape((a.directory / "history.qbc").read_bytes())
    ids = tape.read(0, PREFIX)
    info = identity(a.model, Tape.build([ids]), ids)
    first = {"format": FORMAT, "identity": info, "segments": manifest["segments"][:2]}
    if (
        native["identity"] != info
        or build["identity"] != info
        or native["method"] != "stock_layer_audit"
        or native["anchor_tokens"]
        or not native["passed"]
        or native["build_sha256"] != digest(a.build)
        or native["layer_sha256"]
        != [x["kv_sha256"] for x in build["segments"][-1]["layers"]]
        or sha256(json.dumps(first, indent=2).encode()).hexdigest()
        != build["manifest_sha256"]
        or ref["history_sha256"] != sha256(tape.data).hexdigest()
        or tape.size != N
        or ref["context"] != settings(a.model)
        or manifest["format"] != FORMAT
        or json.loads((a.model / "config.json").read_bytes()).get(
            "rope_traditional", False
        )
        or len(native["layer_sha256"]) != LAYERS
    ):
        raise ValueError("Expected matching inputs and independent full-width audit")
    store = PackedArchive(a.directory, info, first["segments"])
    controls = {
        r["offset"]: r
        for r in ref["cases"]
        if r["prefix"] == PREFIX and r["kind"] == "held_out"
    }
    blocks = {i: tape.read(i, i + BLOCK) for i in a.offsets}
    if any(
        sha256(row.tobytes()).hexdigest() != controls[i]["block_sha256"]
        for i, row in blocks.items()
    ):
        raise ValueError("Changed held-out text")
    return store, native, controls, blocks


class Recent:
    """Use the existing historical states, allow only the final 16k in attention."""

    def __init__(self, cache):
        self.cache = cache
        self.offset = cache.offset

    def update_and_fetch(self, k, v):
        keys, values = self.cache.update_and_fetch(k, v)
        self.keys = keys[:, :, self.offset - HISTORY :]
        self.values = values[:, :, self.offset - HISTORY :]
        return self.keys, self.values


def run(a):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise ValueError("Expected Metal")
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    store, ref, controls, test = load(a)
    phase = phases(PREFIX)
    out = head(a.model)
    base = [
        out.embed_tokens(mx.array(test[i], dtype=mx.int32)[None]) for i in a.offsets
    ]
    mx.eval(base, phase)
    changed = base.copy()
    recent = base.copy()
    for j in range(LAYERS):
        block = decoder(a.model, j)
        cache = FullWidthBuffer(
            init_cache(j, PREFIX, PREFIX, store, ref["layer_sha256"])
        )
        for arm in (base, recent, changed):
            if arm is changed:
                # One transformation per layer. Keep baseline K for a digest check.
                alternate = init_alternate(cache, phase)
            active = alternate if arm is changed else cache
            for k, state in enumerate(arm):
                rows = [state]
                pass_rows(block, Recent(active) if arm is recent else active, rows)
                if active.trim(BLOCK) != BLOCK or active.offset != PREFIX:
                    raise ValueError("Suffix contaminated the prefix")
                arm[k] = rows[0]
        if [tensor_signature(x, PREFIX) for x in (cache.keys, cache.values)] != ref[
            "layer_sha256"
        ][j]:
            raise ValueError("Original KV changed")
        del block, active, alternate, cache
        if (j + 1) % 7 == 0:
            print(j + 1, round(perf_counter() - start, 2), flush=True)
    if (
        store.packed_read != store.packed_bytes
        or store.bytes_read != ref["identity"]["kv_bytes"]
    ):
        raise ValueError("Incorrect read volume")
    results = []
    for i, x, y, z in zip(a.offsets, base, changed, recent, strict=True):
        item = {"offset": i}
        for name, h in (("stock", x), ("adjusted", y), ("recent", z)):
            h = out.norm(h)
            scores = measure(out, h)
            quality = metrics(out.embed_tokens.as_linear, h, test[i].tolist())
            if name == "stock" and (
                scores != controls[i]["scores"] or quality != controls[i]["history"]
            ):
                raise ValueError("Control did not reproduce the unmodified run")
            item[name] = {"scores": scores, "quality": quality}
        results.append(item)
    return {
        "script": digest(Path(__file__)),
        "sha256": {k: digest(getattr(a, k)) for k in ("audit", "quality", "build")},
        "original_context": settings(a.model),
        "tokens": PREFIX,
        "factor": FACTOR,
        "keep_recent": HISTORY,
        "first_pair": START,
        "layers": LAYERS,
        "packed_bytes_read": store.packed_read,
        "cases": results,
        "elapsed_s": perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


def init_alternate(cache, phase):
    from mlx_lm.models.cache import KVCache

    copy = KVCache()
    copy.keys = rotate(cache.keys, phase)
    copy.values = cache.values
    copy.offset = cache.offset
    mx.eval(copy.keys)
    return FullWidthBuffer(copy)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("audit", "build", "quality", "directory", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--offsets", type=int, nargs="+", choices=OFFSETS, default=list(OFFSETS)
    )
    p.add_argument("--extrapolate", action="store_true", required=True)
    a = p.parse_args()
    if (
        a.out.exists()
        or not a.out.parent.is_dir()
        or len(set(a.offsets)) != len(a.offsets)
    ):
        p.error("Choose distinct offsets and a fresh output")
    report = run(a)
    save_progress(a.out, report)
    print([(x["stock"]["quality"], x["adjusted"]["quality"]) for x in report["cases"]])
