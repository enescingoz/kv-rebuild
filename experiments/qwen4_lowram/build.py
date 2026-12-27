"""Build a reusable Qwen4 text prefix. Only a completed checkpoint advances the cursor."""

import argparse
import fcntl
import gc
import os
import resource
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import numpy as np

from footprint import peak_bytes

from .corpus import MAX_PREFIX, encoder, history
from .document import encode_document
from .history import (
    CHUNK,
    previous,
    read_report,
    read_tokens,
    report_path,
    save_json,
    sha,
    state_path,
    tokens,
)
from .prefill import PrefillCache, tile_selector
from .weights import MODEL, REVISION, Store, digest, empty_cache, state_digests


def log(*values):
    print(
        f"{time.strftime('%H:%M:%S')} {(peak_bytes() or 0) / 1e9:.3f} GB",
        *values,
        flush=True,
    )


@contextmanager
def exclusive(root):
    with (root / ".build.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def get_recurrent(root, start):
    if not start:
        return {}
    report = read_report(root, start)
    file = state_path(root, start)
    if sha(file.read_bytes()) != report["state_sha256"]:
        raise ValueError("Recurrent snapshot digest mismatch")
    return mx.load(str(file))


def recurrent(i, snapshot):
    cache = empty_cache(i)
    if snapshot:
        for j in range(len(cache.cache)):
            cache[j] = snapshot[f"{i}.{j}"]
    return cache


def part(
    st, root, ids, start, end, tile, compare=False, grouped=False, *, document=None
):
    tic = time.perf_counter()
    before = st.read
    previous_report = read_report(root, start) if start else None
    if previous_report and not np.array_equal(
        read_tokens(root, previous_report["tokens"]), ids[:start]
    ):
        raise ValueError("Prefix changed on resume")
    tape = tokens(root, ids[:end], document=document)
    snapshot = get_recurrent(root, start)
    result = {}
    log("begin", start, end, "tile", tile)
    inputs = [
        mx.array(ids[a : min(a + CHUNK, end)].astype("<i4"))[None]
        for a in range(start, end, CHUNK)
    ]
    embed = st.embed()
    hidden = [mx.tile(embed(x), (1, 1, st.c.hc_count)) for x in inputs]
    mx.eval(hidden)
    del embed
    layers = []
    for i in range(st.c.num_hidden_layers):
        t0 = time.perf_counter()
        layer = st.layer(i)
        if layer.is_linear:
            cache = recurrent(i, snapshot)
        else:
            cache = PrefillCache(root, i, start, end)
            original = tile_selector(layer.self_attn.indexer, tile, grouped)
        load = time.perf_counter() - t0
        for j, x in enumerate(inputs):
            y = layer(hidden[j], x, None if layer.is_linear else "causal", cache, None)
            mx.eval(y, cache.state)
            hidden[j] = y
        elapsed = time.perf_counter() - t0
        row = {"i": i, "load": load, "forward": elapsed - load}
        if compare:
            row["state"] = state_digests(cache)
        if layer.is_linear:
            for j, a in enumerate(cache.cache):
                result[f"{i}.{j}"] = a
        else:
            row["segments"] = cache.persist(root, i, start, end)
            del layer.self_attn.indexer.select_from_projected
            del original
        row["seconds"] = time.perf_counter() - t0
        layers.append(row)
        del layer, cache
        if i % 4 == 3:
            gc.collect()
            log(
                "layer",
                i + 1,
                "of 40",
                f"{row['seconds']:.2f}s",
                "elapsed",
                round(time.perf_counter() - tic, 1),
            )
    end_rows = {
        str(start + j * CHUNK + x.shape[1]): digest(x) for j, x in enumerate(hidden)
    }
    result["last"] = mx.contiguous(y[:, -1:])
    mx.eval(result)
    path = state_path(root, end)
    temp = path.with_name("writing.safetensors")
    mx.save_safetensors(str(temp), result)
    with temp.open("rb") as f:
        os.fsync(f.fileno())
    temp.replace(path)
    report = {
        "start": start,
        "end": end,
        "model": MODEL,
        "revision": REVISION,
        "tile": tile,
        "grouped": grouped,
        "chunk": CHUNK,
        "tokens": tape,
        "hidden": end_rows,
        "layers": layers,
        "state_sha256": sha(path.read_bytes()),
        "state_bytes": path.stat().st_size,
        "previous": sha(report_path(root, start).read_bytes()) if start else None,
        "weight_bytes_without_ngram": st.read - before,
        "peak_process_bytes": peak_bytes(),
        "peak_resident_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "elapsed": time.perf_counter() - tic,
    }
    save_json(report_path(root, end), report)
    log(
        "checkpoint",
        end,
        "seconds",
        round(report["elapsed"], 2),
        "state",
        report["state_sha256"][:16],
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--through", type=int, help="Railway log benchmark length")
    source.add_argument(
        "--file", type=Path, help="Entire UTF-8 document for local chat"
    )
    p.add_argument("--segment", type=int, default=32768)
    p.add_argument("--grouped", action="store_true")
    p.add_argument("--tile", type=int, default=128)
    p.add_argument("--reserve-gb", type=int, default=50)
    p.add_argument("--state-digests", action="store_true")
    args = p.parse_args()
    if args.through is not None and (
        not 0 < args.through <= MAX_PREFIX
        or (args.through != MAX_PREFIX and args.through % CHUNK)
    ):
        p.error("Target must be 1M or a positive multiple of 2048 below 1M")
    if (
        args.segment <= 0
        or args.segment % CHUNK
        or args.tile < 4
        or args.tile % 4
        or args.reserve_gb < 0
    ):
        p.error("Invalid segment, tile or reserve")
    document = None
    if args.file:
        # Keep a personal archive private and reject oversized inputs before
        # any checkpoint write. A raw path is never saved in its manifest.
        os.umask(0o077)
        ids, document = encode_document(encoder(args.model), args.file.read_bytes())
        args.through = len(ids)
        log("source tokens", document["tokens"], "framed length", args.through)
    root = args.root
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    mx.set_cache_limit(16 << 20)
    with exclusive(root):
        start = previous(root)
        if start:
            old = read_report(root, start)["tokens"]
            if old.get("document") != document:
                raise ValueError(
                    "Different input. Use a separate --root for each document"
                )
            if document is not None and not np.array_equal(
                read_tokens(root, old), ids[:start]
            ):
                raise ValueError("Saved document prefix changed")
        if start >= args.through:
            log("already at", start)
            return
        if document is None:
            ids, anchors = history(encoder(args.model), args.through)
            log("anchors", anchors)
        st = Store(args.model, root)
        try:
            while start < args.through:
                end = min(start + args.segment, args.through)
                if (
                    shutil.disk_usage(root).free
                    < args.reserve_gb * 10**9 + 24000 * (end - start) + 100_000_000
                ):
                    raise OSError(
                        "Insufficient disk space for next segment with requested reserve"
                    )
                part(
                    st,
                    root,
                    ids,
                    start,
                    end,
                    args.tile,
                    args.state_digests,
                    args.grouped,
                    document=document,
                )
                start = end
                gc.collect()
                mx.clear_cache()
        finally:
            st.close()


if __name__ == "__main__":
    main()
