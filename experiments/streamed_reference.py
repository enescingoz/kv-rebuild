"""Verify a dense suffix with both KV heads and only one hidden block in flight.

Use original MLX-LM decoder blocks. The optional direct cache changes only how
the newly projected rows are appended. Every layer must match both complete
historical tensor digests before the next checkpoint is published.
"""

import argparse
import json
import os
import shutil
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache
from tokenizers import Tokenizer

from check_seek import N, save_progress
from dense_reference import BLOCK, CONTEXT, digest, identity, measure, prepare, raw
from full_reference import (
    anchor_metadata,
    branch_inputs,
    init_cache,
    pass_rows,
    settings,
    tensor_signature,
    verify_choices,
)
from native import DEFAULT_MODEL, LAYERS
from packed_archive import PackedArchive
from reference_checkpoint import Journal
from staged_dense import HIDDEN, decoder, head


class FullWidthBuffer(KVCache):
    """One writer. The layer consumes ordinary (batch, 2, positions, 128) tensors."""

    def __init__(self, cache):
        super().__init__()
        self.keys, self.values, self.offset = cache.keys, cache.values, cache.offset
        shape = self.keys.shape
        if (
            len(shape) != 4
            or shape != (1, 2, shape[2], 128)
            or self.values.shape != shape
            or not 0 <= self.offset <= shape[2]
            or any(a.dtype != mx.bfloat16 for a in (self.keys, self.values))
        ):
            raise ValueError("Expected a preallocated BF16 Qwen cache")
        self.storage_views = [a.view(mx.uint16) for a in (self.keys, self.values)]
        mx.eval(self.storage_views)
        self.views = [memoryview(x).cast("B") for x in self.storage_views]
        if any(x.readonly for x in self.views):
            raise ValueError("Need writable shared buffers")

    def update_and_fetch(self, keys, values):
        width = keys.shape[2] if keys.ndim == 4 else 0
        capacity = self.keys.shape[2]
        if (
            keys.shape != (1, 2, width, 128)
            or values.shape != keys.shape
            or not 0 < width <= BLOCK
            or self.offset + width > capacity
            or keys.dtype != mx.bfloat16
            or values.dtype != mx.bfloat16
        ):
            raise ValueError("Invalid KV append")
        mx.eval(keys, values)
        mx.synchronize()
        for buf, rows in zip(self.views, (keys, values), strict=True):
            for h in (0, 1):
                start = (capacity * h + self.offset) * 256
                buf[start : start + width * 256] = raw(rows[:, h : h + 1]).tobytes()
        self.offset += width
        return self.keys_and_values()


def read_rows(f, width):
    if not 0 < width <= BLOCK:
        raise ValueError("Invalid hidden block")
    values = np.fromfile(f, dtype="<u2", count=width * HIDDEN)
    if values.size != width * HIDDEN:
        raise ValueError("Truncated hidden rows")
    x = mx.array(values.reshape(1, width, HIDDEN)).view(mx.bfloat16)
    mx.eval(x)
    return x


def seed(model, ids, proposed, path):
    embedding = head(model).embed_tokens
    with path.open("wb") as f:
        for sequence in (ids.reshape(-1, BLOCK), *proposed):
            for tokens in sequence:
                f.write(
                    raw(embedding(mx.array(tokens, dtype=mx.int32)[None])).tobytes()
                )


def forward(block, cache, source, append, widths, n, expected):
    """Verify each KV digest before appending any private prompt."""
    with source.open("rb") as f:
        for j, group in enumerate(widths):
            for width in group:
                rows = [read_rows(f, width)]
                pass_rows(block, cache, rows)
                append(rows[0])
            if not j:
                if cache.offset != n:
                    raise ValueError("Incomplete reference prefix")
                actual = [tensor_signature(x, n) for x in (cache.keys, cache.values)]
                if actual != expected:
                    raise ValueError("Different full-width KV")
            else:
                if cache.offset != n + sum(group):
                    raise ValueError("Private position mismatch")
                cache.trim(sum(group))
                if cache.offset != n:
                    raise ValueError("Private state leaked")
        if f.read(1):
            raise ValueError("Unexpected reference rows")
    return actual


def finish(path, source, widths, n, candidate, last):
    output = head(path)
    rows = []
    with source.open("rb") as f:
        f.seek((sum(widths[0]) - BLOCK) * HIDDEN * 2)
        observed = measure(output, output.norm(read_rows(f, BLOCK)))
        if observed != last:
            raise ValueError("Different final prefill signature")
        for j, group in enumerate(widths[1:]):
            scores = [measure(output, output.norm(read_rows(f, w))) for w in group]
            rows.append(
                {"prefix": n, "question": j, "input_tokens": group[0], "scores": scores}
            )
        if f.read(1):
            raise ValueError("Unexpected data after branches")
    return observed, rows, verify_choices(rows, candidate)


def run(a):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("The reference requires MLX Metal attention")
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    context = settings(a.model)
    candidate = json.loads(a.probe.read_bytes())
    build = json.loads(a.build.read_bytes())
    n = build["tokens_verified"]
    if (
        build["identity"]["tokens"] != n
        or not 2 * BLOCK <= n <= N
        or n % BLOCK
        or not candidate["after_all_tokens"]
        or candidate["build_sha256"] != digest(a.build)
        or build["segments"][-1]["end"] != n
    ):
        raise ValueError("Expected a matching full-input probe")
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    tape, ids = prepare(tok, n, a.ids)
    info = identity(a.model, tape, ids)
    if candidate["identity"] != info or build["identity"] != info:
        raise ValueError("Wrong input or model")
    proposed = branch_inputs(tok, candidate["branches"], n, a.extrapolate)
    offset = 0
    store = signatures = None
    if a.anchor:
        ref = json.loads(a.anchor.read_bytes())
        offset, signatures = anchor_metadata(ref, a.model, ids)
        store = PackedArchive(a.directory, info)
    widths = [
        [BLOCK] * ((n - offset) // BLOCK),
        *[[len(part) for part in seq] for seq in proposed],
    ]
    expected = [item["kv_sha256"] for item in build["segments"][-1]["layers"]]
    if len(expected) != LAYERS or offset % BLOCK or not widths[0]:
        raise ValueError("Inconsistent checkpoint geometry")
    inputs = {
        "identity": info,
        "build": digest(a.build),
        "probe": digest(a.probe),
        "anchor": digest(a.anchor) if a.anchor else None,
        "direct": a.direct,
        "implementation": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("streamed_reference", "full_reference", "reference_checkpoint")
        },
    }
    scratch_bytes = sum(map(sum, widths)) * HIDDEN * 2
    journal = Journal(a.checkpoint, inputs)
    if journal.ready():
        source, hashes, timings = journal.validated(expected)
        # A power loss between publishing a new checkpoint and retiring its
        # predecessor can leave the previous scratch file beside it.
        previous = journal.data(journal.depth - 1)
        if (
            previous.is_file()
            and not previous.is_symlink()
            and previous.stat().st_size == scratch_bytes
        ):
            previous.unlink()
    else:
        hashes, timings = [], []
        source = journal.data(0)
    if (
        len(hashes) < LAYERS
        and shutil.disk_usage(a.checkpoint).free
        < (1 if hashes else 2) * scratch_bytes + a.reserve_gb * 10**9
    ):
        raise OSError("Insufficient space for two hidden-state checkpoints")
    if not hashes:
        seed(a.model, ids[offset:], proposed, source)
    del ids, tape, tok
    mx.clear_cache()
    resumed = len(hashes)
    for i in range(resumed, LAYERS):
        t = perf_counter()
        cache = init_cache(i, n, offset, store, signatures)
        if a.direct:
            cache = FullWidthBuffer(cache)
        with journal.writing(hashes, timings) as append:
            result = forward(
                decoder(a.model, i), cache, source, append, widths, n, expected[i]
            )
            hashes.append(result)
            timings.append(perf_counter() - t)
        mx.synchronize()
        del cache
        mx.clear_cache()
        if i == 0:
            source.unlink()
        source = journal.data(i + 1)
        print(
            "streamed",
            n,
            i + 1,
            round(timings[-1], 3),
            mx.get_peak_memory(),
            flush=True,
        )
    last, branches, count = finish(
        a.model, source, widths, n, candidate["branches"], build["segments"][-1]["last"]
    )
    return {
        "method": "stock_layer_audit",
        "row_storage": "disk",
        "bytes_per_checkpoint": scratch_bytes,
        "implementation": inputs["implementation"],
        "hidden_file_sha256": digest(source),
        "direct_buffer": a.direct,
        "identity": info,
        "context": context,
        "extrapolated": any(n + sum(g) > CONTEXT for g in widths[1:]),
        "build_sha256": inputs["build"],
        "probe_sha256": inputs["probe"],
        "anchor_sha256": inputs["anchor"],
        "anchor_tokens": offset,
        "independently_computed_rows": n - offset,
        "layer_sha256": hashes,
        "layer_seconds": timings,
        "last": last,
        "branches": branches,
        "predictions": count,
        "passed": True,
        "resumed_at_layer": resumed,
        "checkpoint_layers": 1,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "elapsed_s": perf_counter() - start,
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "probe", "checkpoint", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--anchor", type=Path)
    p.add_argument("--directory", type=Path)
    p.add_argument("--ids", type=Path)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--reserve-gb", type=int, default=0)
    p.add_argument("--direct", action="store_true")
    p.add_argument("--extrapolate", action="store_true")
    a = p.parse_args()
    if (
        a.reserve_gb < 0
        or bool(a.anchor) != bool(a.directory)
        or a.out.exists()
        or not a.out.parent.is_dir()
    ):
        p.error("Use --directory only with --anchor and a fresh report path")
    save_progress(a.out, run(a))
