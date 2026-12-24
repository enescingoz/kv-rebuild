"""Measure a two-head verifier at 4M, projecting every input at layer one.

Only the final 512 prefix rows and new inputs need attention at this depth.
The earlier queries would be required for any subsequent layer.
"""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from attention_widths import compare, direct
from check_seek import N, save_progress
from cone import Tape
from dense_heads import group_attention, project
from dense_reference import (
    BLOCK,
    QUESTIONS,
    digest,
    identity,
    prepare,
    raw,
)
from experiment import encode
from first_layer import projected
from footprint import peak_bytes
from full_reference import init_cache, pass_rows, settings, tensor_signature
from native import DEFAULT_MODEL
from query_boundary import report_step, verify
from staged_dense import decoder, head
from streamed_reference import FullWidthBuffer


def inputs(a):
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    control = json.loads(a.control.read_bytes())
    reference = json.loads(a.reference.read_bytes())
    prompts = [[encode(tok, q), encode(tok, "\n")] for q in QUESTIONS]
    if a.tape:
        tape = Tape(a.tape.read_bytes())
        if tape.size != N:
            raise ValueError("Need the complete archived stream")
        ids = tape.read(0, N)
    else:
        tape, ids = prepare(tok, N)
    info = identity(a.model, tape, ids)
    last = next(r for r in control["rows"] if r["n"] == N)
    if (
        control["mode"] != "full"
        or not control["aligned"]
        or control["identity"] != info
        or reference["identity"] != info
        or reference["control_sha256"] != digest(a.control)
        or reference["method"] != "reference"
        or reference["input_ids"] != prompts
        or reference["context"] != settings(a.model)
        or reference["kv_sha256"] != last["kv_sha256"]
        or not last["outputs"][str(BLOCK)]["suffix_kv_matches_projected"]
    ):
        raise ValueError("Different model, history, control or query")
    return reference, last["outputs"][str(BLOCK)], ids


def embed(path, ids, prompts):
    """Compact the input embeddings only. No projected K or V is reused."""
    unique, index = np.unique(ids, return_inverse=True)
    if not np.array_equal(unique[index], ids):
        raise ValueError("Input ordering differs")
    embedder = head(path).embed_tokens
    table = mx.contiguous(embedder(mx.array(unique, dtype=mx.int32)))

    def lookup(row):
        return embedder(mx.array(row, dtype=mx.int32)[None])

    last = lookup(ids[-BLOCK:])
    queries = [[lookup(x) for x in group] for group in prompts]
    mx.eval(table, last, queries)
    return table, index.astype(np.int32).reshape(-1, BLOCK), last, queries


def width_check(layer, cache, inputs):
    """Test the split kernel directly on this same full prefix."""
    results = []
    n = cache.offset
    for width in (6, 7, 8):
        fork = SimpleNamespace(offset=n, tail=None)
        q = project(layer, mx.contiguous(inputs[:, :width]), fork)
        k, v = cache.update_and_fetch(*fork.tail)
        target = raw(direct(q, k, v, layer.self_attn.scale))
        before, after = [
            int(np.count_nonzero(target != raw(compare(q, k, v, fn))))
            for fn in (direct, group_attention)
        ]
        if cache.trim(width) != width or cache.offset != n:
            raise ValueError("Width test contaminated prefix")
        results.append(
            {
                "width": width,
                "values": target.size,
                "old_unequal": before,
                "fixed_unequal": after,
            }
        )
    return results


def run(a):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("Use MLX Metal for these controls")
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    ref, target, ids = inputs(a)
    table, rows, last, queries = embed(a.model, ids, ref["input_ids"])
    table_bytes = table.nbytes
    del ids
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    layer = decoder(a.model, 0)
    model = SimpleNamespace(embed_tokens=table.__getitem__, layers=[layer])
    cache = FullWidthBuffer(init_cache(0, N, 0, None, None))
    peaks = {"initialized": peak_bytes()}
    t = perf_counter()
    for row in rows[:-1]:
        k, v = projected(model, row)
        cache.update_and_fetch(layer.self_attn.rope(k, offset=cache.offset), v)
    before_suffix = perf_counter() - t
    peaks["projected"] = peak_bytes()
    del model, table, rows
    mx.synchronize()
    mx.clear_cache()
    print("projected", cache.offset, peaks, flush=True)
    t = perf_counter()
    suffix = [last]
    pass_rows(layer, cache, suffix)
    observed = report_step(suffix[0], t)
    if cache.offset != N or any(
        observed[k] != target[k] for k in ("hidden", "elements")
    ):
        raise ValueError("Different last block")
    hashes = [tensor_signature(x, N) for x in (cache.keys, cache.values)]
    if hashes != ref["kv_sha256"]:
        raise ValueError("Different full prefix KV")
    peaks["suffix"] = peak_bytes()
    print("last 512 and two-head prefix match", peaks["suffix"], flush=True)
    outputs = []
    for prompts in queries:
        pair = []
        for x in prompts:
            t = perf_counter()
            sequence = [x]
            pass_rows(layer, cache, sequence)
            pair.append(report_step(sequence[0], t))
        outputs.append(pair)
        cache.trim(sum(x.shape[1] for x in prompts))
        if cache.offset != N:
            raise ValueError("Branch left private KV in the prefix")
    verify(outputs, ref["queries"])
    peaks["queries"] = peak_bytes()
    checks = width_check(layer, cache, queries[0][0])
    if [tensor_signature(x, N) for x in (cache.keys, cache.values)] != hashes:
        raise ValueError("Changed prefix after branches")
    peaks["widths"] = peak_bytes()
    return {
        "method": "two_head_direct_writes",
        "layers_tested": 1,
        "context": settings(a.model),
        "extrapolated": True,
        "identity": ref["identity"],
        "control_sha256": digest(a.control),
        "reference_sha256": digest(a.reference),
        "implementation": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "stream_boundary",
                "streamed_reference",
                "dense_heads",
                "attention_widths",
            )
        },
        "kv_sha256": hashes,
        "cache_bytes": cache.nbytes,
        "raw_embedding_table_bytes": table_bytes,
        "projection_before_suffix_s": before_suffix,
        "suffix": observed,
        "queries": outputs,
        "attention_widths": checks,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "process_peaks": peaks,
        "elapsed_s": perf_counter() - start,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tape", type=Path)
    for k in ("control", "reference", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--extrapolate", action="store_true", required=True)
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Use a fresh output path")
    report = run(args)
    save_progress(args.out, report)
    print(report["attention_widths"], report["process_peaks"])
