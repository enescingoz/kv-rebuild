"""Check first-layer prompts and single-token updates after all 4,194,304 IDs.

No vocabulary scores or predictions are possible with only this layer. The
second step always supplies a newline so the two implementations get identical
input independent of the model. Compare all hidden bytes by digest.
"""

import argparse
import gc
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
from tokenizers import Tokenizer

from check_seek import N
from dense_archive import ForkLayer
from dense_batch import LayerView
from dense_heads import hidden_step
from dense_reference import (
    BLOCK,
    CONTEXT,
    QUESTIONS,
    digest,
    fingerprint,
    identity,
    prepare,
    raw,
)
from experiment import encode
from first_layer import dictionary, gather_kv, projected
from full_reference import init_cache, pass_rows, settings, tensor_signature
from native import DEFAULT_MODEL
from packed_archive import HEAD_ROW, UncachedArchive, segment_path, write_segment
from prefetch_head import PrefetchHead
from staged_dense import decoder, head
from unified_head import UnifiedHead


def reference(model, ids, prompts):
    """Project every token in stock 512-row shapes. Retain both heads."""
    n = len(ids)
    layer = model.layers[0]
    cache = init_cache(0, n, 0, None, None)
    start = perf_counter()
    for row in ids.reshape(-1, BLOCK):
        k, v = projected(model, row)
        cache.update_and_fetch(layer.self_attn.rope(k, offset=cache.offset), v)
        mx.eval(cache.keys, cache.values)
    elapsed = perf_counter() - start
    if cache.offset != n:
        raise ValueError("Incomplete first-layer prefix")
    hashes = [tensor_signature(x, n) for x in (cache.keys, cache.values)]
    results = []
    for seq in prompts:
        out = []
        for tokens in seq:
            start = perf_counter()
            values = [model.embed_tokens(mx.array(tokens, dtype=mx.int32)[None])]
            pass_rows(layer, cache, values)
            out.append(report_step(values[0], start))
        cache.trim(cache.offset - n)
        results.append(out)
    return hashes, results, elapsed


def report_step(x, start):
    mx.eval(x)
    duration = perf_counter() - start
    return {"elements": x.size, "hidden": fingerprint(x), "seconds": duration}


class FirstLayerFiles(UncachedArchive):
    """A disposable single layer in the same segment format as the 28-layer reader."""

    def __init__(self, root, pool, model, ids):
        self.root = root
        self.pool = pool
        self.size = len(ids)
        self.packed_read = self.bytes_read = self.packed_bytes = 0
        self.segments = [
            {"start": i, "rows": min(CONTEXT, len(ids) - i)}
            for i in range(0, len(ids), CONTEXT)
        ]
        table, index = dictionary(model, ids, True)
        checks = [sha256(), sha256()]
        for h in (0, 1):
            pair = gather_kv(model, index, table, h)
            for t, key in enumerate(("k", "v")):
                buf = memoryview(raw(pair[t])).cast("B")
                checks[t].update(buf)
                for seg in self.segments:
                    i = seg["start"]
                    data = buf[i * HEAD_ROW : (i + seg["rows"]) * HEAD_ROW]
                    stats = write_segment(segment_path(root, i, 0, h, key), data)
                    self.packed_bytes += stats["bytes"]
                    del data
                del buf
            del pair
        self.hashes = [c.hexdigest() for c in checks]


def read_queries(model, store, prompts, ahead):
    slab = LayerView(store, store.size)
    results = []
    for seq in prompts:
        first = perf_counter()
        capacity = store.size + sum(map(len, seq))
        workspace = (
            PrefetchHead(capacity, keys_only=True, layers=1)
            if ahead
            else nullcontext(UnifiedHead(capacity))
        )
        out = []
        caches = [[ForkLayer(slab, 0, store.size)]]
        with workspace as scratch:
            for tokens in seq:
                start = first if not out else perf_counter()
                x = hidden_step(
                    None,
                    model,
                    slab,
                    caches,
                    [tokens],
                    1,
                    scratch=scratch,
                    layers=model.layers,
                )[0]
                out.append(report_step(x, start))
        del scratch, workspace
        results.append(out)
    steps = sum(map(len, prompts))
    if (
        store.packed_read != steps * store.packed_bytes
        or store.bytes_read != steps * store.size * 4 * HEAD_ROW
    ):
        raise ValueError("Unexpected archive reads")
    return results


def verify(results, expected):
    for x, y in zip(results, expected, strict=True):
        for a, b in zip(x, y, strict=True):
            if a["hidden"] != b["hidden"] or a["elements"] != b["elements"]:
                raise ValueError("First-layer hidden states differ")


def run(args):
    mx.set_cache_limit(8 << 20)
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tape, ids = prepare(tok, N)
    info = identity(args.model, tape, ids)
    control = json.loads(args.control.read_bytes())
    if (
        control["identity"] != info
        or control["mode"] != "full"
        or not control["aligned"]
    ):
        raise ValueError("Expected full projection control")
    signatures = next(r["kv_sha256"] for r in control["rows"] if r["n"] == N)
    model = SimpleNamespace(
        embed_tokens=head(args.model).embed_tokens, layers=[decoder(args.model, 0)]
    )
    prompts = [[encode(tok, q), encode(tok, "\n")] for q in QUESTIONS]
    if any(len(seq[1]) != 1 or sum(map(len, seq)) > BLOCK for seq in prompts):
        raise ValueError("Unexpected input shape")
    result = {
        "method": args.mode,
        "identity": info,
        "layers_tested": 1,
        "control_sha256": digest(args.control),
        "context": settings(args.model),
        "extrapolated": True,
        "input_ids": prompts,
    }
    if args.mode == "reference":
        hashes, outputs, elapsed = reference(model, ids, prompts)
        result["projection_s"] = elapsed
    else:
        ref = json.loads(args.reference.read_bytes())
        if (
            ref["method"] != "reference"
            or ref["kv_sha256"] != signatures
            or any(
                ref[key] != result[key]
                for key in (
                    "identity",
                    "input_ids",
                    "layers_tested",
                    "control_sha256",
                    "context",
                    "extrapolated",
                )
            )
        ):
            raise ValueError("Different first-layer reference")
        with (
            tempfile.TemporaryDirectory(dir=args.out.parent) as tmp,
            ThreadPoolExecutor(4) as pool,
        ):
            start = perf_counter()
            store = FirstLayerFiles(Path(tmp), pool, model, ids)
            hashes = store.hashes
            result["pack_s"] = perf_counter() - start
            gc.collect()
            mx.clear_cache()
            outputs = read_queries(model, store, prompts, args.mode == "keys")
            verify(outputs, ref["queries"])
            result.update(
                reference_sha256=digest(args.reference),
                packed_bytes=store.packed_bytes,
                packed_bytes_read=store.packed_read,
                segments=len(store.segments),
            )
    if hashes != signatures:
        raise ValueError("First-layer KV differs from the full projection")
    result.update(
        queries=outputs, kv_sha256=hashes, peak_mlx_bytes=mx.get_peak_memory()
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("reference", "direct", "keys"))
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extrapolate", action="store_true", required=True)
    cli = p.parse_args()
    if (
        (cli.mode == "reference") != (cli.reference is None)
        or cli.out.exists()
        or not cli.out.parent.is_dir()
    ):
        p.error("Use a fresh path and supply --reference only for the two readers")
    report = run(cli)
    with cli.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["method"], report["peak_mlx_bytes"])
