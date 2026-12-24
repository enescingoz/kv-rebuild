"""Audit predictions after a complete prompt with stock MLX-LM decoder blocks.

One layer at a time, both KV heads together. No packed files are needed for a
from-zero reference. A longer audit may start from a separately fingerprinted
prefix. In that mode every historical tensor must match before use.

A proposed greedy continuation supplies previous input IDs only. The verifier
applies the original projection and argmax at every step, including the first,
and requires byte-identical hidden and logit fingerprints at every step.
"""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache
from tokenizers import Tokenizer

from check_seek import N, save_progress
from cone import Tape
from dense_reference import (
    BLOCK,
    CONTEXT,
    QUESTIONS,
    digest,
    identity,
    measure,
    prepare,
)
from experiment import encode
from native import DEFAULT_MODEL, LAYERS
from packed_archive import HEAD_ROW, PackedArchive
from reference_checkpoint import Journal
from staged_dense import decoder, embed_all, head


def settings(model):
    config = json.loads((model / "config.json").read_bytes())
    keys = (
        "max_position_embeddings",
        "rope_theta",
        "rope_scaling",
        "use_sliding_window",
    )
    values = {k: config.get(k) for k in keys}
    if tuple(values.values()) != (CONTEXT, 1000000, None, False):
        raise ValueError("Use the unmodified Qwen2.5-1.5B position settings")
    return values


def branch_inputs(tok, rows, n, extrapolate):
    branches = []
    for j, (prompt, row) in enumerate(zip(QUESTIONS, rows, strict=True)):
        inputs = encode(tok, prompt)
        scores = row["scores"]
        if (
            row["question"] != j
            or row["prefix"] != n
            or row["input_tokens"] != len(inputs)
            or len(scores) != 4
        ):
            raise ValueError("Expected four predictions after the complete input")
        width = len(inputs) + len(scores) - 1
        if width > BLOCK or (n + width > CONTEXT and not extrapolate):
            raise ValueError("Check context settings and prompt length")
        branches.append([inputs] + [[s["token"]] for s in scores[:-1]])
    return branches


def anchor_metadata(ref, model, ids):
    n = ref["identity"]["tokens"]
    if not 0 < n < len(ids) or n % BLOCK:
        raise ValueError("Invalid anchor length")
    if ref["identity"] != identity(model, Tape.build([ids[:n]]), ids[:n]):
        raise ValueError("Reference prefix uses different settings or input")
    if ref.get("method") in {"stock_mlx_lm", "stock_layer_audit"}:
        signatures = ref["layer_sha256"]
        if ref["method"] == "stock_layer_audit" and not ref.get("passed"):
            raise ValueError("Unverified anchor")
    elif ref.get("native_blocks_exact") == CONTEXT // BLOCK and "suffix_blocks" in ref:
        signatures = [layer["kv_sha256"] for layer in ref["layers"]]
    else:
        raise ValueError("Use a separate full-width reference for the anchor")
    if len(signatures) != LAYERS:
        raise ValueError("Missing layer fingerprints")
    return n, signatures


def tensor_signature(tensor, n):
    if tensor.shape[:2] != (1, 2) or tensor.shape[2] < n or tensor.shape[-1] != 128:
        raise ValueError("Invalid reference cache geometry")
    array = tensor.view(mx.uint16)
    mx.eval(array)
    buf = memoryview(array).cast("B")
    stride = HEAD_ROW * tensor.shape[2]
    h = sha256()
    for start in (0, stride):
        h.update(buf[start : start + n * HEAD_ROW])
    return h.hexdigest()


def init_cache(i, n, offset, store, signatures):
    cache = KVCache()
    # Leave capacity for the private continuations. The cache only returns the
    # prefix ending at its current offset. Later branches overwrite their tail.
    for t, key in enumerate(("k", "v")):
        buf = mx.zeros((1, 2, n + BLOCK, 128), dtype=mx.uint16)
        mx.eval(buf)
        if offset:
            view = memoryview(buf).cast("B")
            for h in (0, 1):
                start = h * (n + BLOCK) * HEAD_ROW
                store.read_head_into(i, h, key, view[start : start + offset * HEAD_ROW])
            del view
        value = buf.view(mx.bfloat16)
        mx.eval(value)
        if offset and tensor_signature(value, offset) != signatures[i][t]:
            raise ValueError(f"Bad anchor at layer {i} {key}")
        setattr(cache, "keys" if t == 0 else "values", value)
    cache.offset = offset
    return cache


def pass_rows(layer, cache, rows):
    for i, x in enumerate(rows):
        y = layer(x, mask=create_attention_mask(x, cache), cache=cache)
        mx.eval(y, cache.keys, cache.values)
        rows[i] = y


def reference_layer(layer, cache, chunks, branches, n):
    pass_rows(layer, cache, chunks)
    if cache.offset != n:
        raise ValueError("Incomplete reference prefill")
    result = [tensor_signature(t, n) for t in (cache.keys, cache.values)]
    for branch in branches:
        pass_rows(layer, cache, branch)
        cache.trim(cache.offset - n)
        if cache.offset != n:
            raise ValueError("Private branch contaminated prefix")
    return result


def verify_choices(reference, candidate):
    count = 0
    for expected, reported in zip(reference, candidate, strict=True):
        for k in ("question", "prefix", "input_tokens"):
            if expected[k] != reported[k]:
                raise ValueError("Wrong prompt or offset")
        for index, (step, actual) in enumerate(
            zip(expected["scores"], reported["scores"], strict=True)
        ):
            if step != actual:
                raise ValueError(
                    f"Mismatch in branch {expected['question']} at step {index}"
                )
            count += 1
    return count


def audit(args):
    started = perf_counter()
    mx.set_cache_limit(8 << 20)
    context = settings(args.model)
    candidate = json.loads(args.probe.read_bytes())
    build = json.loads(args.build.read_bytes())
    n = build["identity"]["tokens"]
    if (
        not BLOCK * 2 <= n <= N
        or n % BLOCK
        or not candidate.get("after_all_tokens")
        or candidate["build_sha256"] != digest(args.build)
        or build["tokens_verified"] != n
        or build["segments"][-1]["end"] != n
    ):
        raise ValueError("Expected a matching build and complete-input probe")
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tape, ids = prepare(tok, n, args.ids)
    info = identity(args.model, tape, ids)
    if candidate["identity"] != info or build["identity"] != info:
        raise ValueError("Input, model or runtime mismatch")
    proposed = branch_inputs(tok, candidate["branches"], n, args.extrapolate)
    store = signatures = None
    offset = 0
    if args.anchor:
        ref = json.loads(args.anchor.read_bytes())
        offset, signatures = anchor_metadata(ref, args.model, ids)
        store = PackedArchive(args.directory, info)
    if n - offset > 2 * CONTEXT:
        raise ValueError("Audit up to 262144 new positions per independent pass")
    inputs = {
        "identity": info,
        "build": digest(args.build),
        "probe": digest(args.probe),
        "anchor": digest(args.anchor) if args.anchor else None,
        "implementation": digest(Path(__file__)),
    }
    journal = Journal(args.checkpoint, inputs) if args.checkpoint else None
    if journal and journal.ready():
        widths = [
            [BLOCK] * ((n - offset) // BLOCK),
            *[[len(part) for part in seq] for seq in proposed],
        ]
        expected = [item["kv_sha256"] for item in build["segments"][-1]["layers"]]
        chunks, branches, hashes, timings = journal.restore(widths, expected)
    else:
        chunks = embed_all(args.model, ids[offset:])
        embed = head(args.model).embed_tokens
        branches = [
            [embed(mx.array(row, dtype=mx.int32)[None]) for row in seq]
            for seq in proposed
        ]
        mx.eval(branches)
        del embed
        hashes = []
        timings = []
    mx.clear_cache()
    resumed = len(hashes)
    for i in range(resumed, LAYERS):
        t = perf_counter()
        cache = init_cache(i, n, offset, store, signatures)
        result = reference_layer(decoder(args.model, i), cache, chunks, branches, n)
        if result != build["segments"][-1]["layers"][i]["kv_sha256"]:
            raise ValueError(f"Different full KV in layer {i}")
        del cache
        mx.clear_cache()
        hashes.append(result)
        timings.append(perf_counter() - t)
        if journal and ((i + 1) % args.checkpoint_layers == 0 or i + 1 == LAYERS):
            journal.commit(chunks, branches, hashes, timings)
        print(
            "reference",
            n,
            i + 1,
            round(timings[-1], 2),
            mx.get_peak_memory(),
            flush=True,
        )
    output = head(args.model)
    last = measure(output, output.norm(chunks[-1]))
    if last != build["segments"][-1]["last"]:
        raise ValueError("Different final prefill block or scores")
    rows = [
        {
            "prefix": n,
            "question": j,
            "input_tokens": seq[0].shape[1],
            "scores": [measure(output, output.norm(x)) for x in seq],
        }
        for j, seq in enumerate(branches)
    ]
    count = verify_choices(rows, candidate["branches"])
    return {
        "method": "stock_layer_audit",
        "resumed_at_layer": resumed,
        "checkpoint_layers": args.checkpoint_layers if journal else None,
        "identity": info,
        "context": context,
        "extrapolated": any(n + len(x[0]) + len(x) - 1 > CONTEXT for x in proposed),
        "build_sha256": digest(args.build),
        "probe_sha256": digest(args.probe),
        "anchor_sha256": digest(args.anchor) if args.anchor else None,
        "anchor_tokens": offset,
        "independently_computed_rows": n - offset,
        "layer_sha256": hashes,
        "layer_seconds": timings,
        "last": last,
        "branches": rows,
        "predictions": count,
        "passed": True,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "elapsed_s": perf_counter() - started,
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument(
        "--ids",
        type=Path,
        help="Original private uint32 little-endian token file, independent of the cache",
    )
    for key in ("build", "probe", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--extrapolate", action="store_true")
    p.add_argument("--anchor", type=Path, help="Validated full-width prefix report")
    p.add_argument(
        "--directory", type=Path, help="Only needed to read a verified anchor"
    )
    p.add_argument(
        "--checkpoint", type=Path, help="Private reference checkpoint directory"
    )
    p.add_argument("--checkpoint-layers", type=int, default=4)
    a = p.parse_args()
    if not 1 <= a.checkpoint_layers <= LAYERS:
        p.error("Invalid checkpoint interval")
    if bool(a.anchor) != bool(a.directory):
        p.error("Use --directory and --anchor together or neither")
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Choose a fresh report path")
    save_progress(a.out, audit(a))
