"""Probe MLX grouped-attention rounding, then compare all Qwen layers on short prompts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache
from tokenizers import Tokenizer

from dense_archive import ForkLayer
from dense_batch import LayerView
from dense_heads import GROUP, group_attention, hidden_step
from dense_reference import digest, identity, measure, prepare, raw
from full_reference import pass_rows, settings, tensor_signature
from native import DEFAULT_MODEL, LAYERS
from packed_archive import PackedArchive
from prefix_audit import check_branches, control_hashes
from staged_dense import decoder, embed_all, head
from unified_head import UnifiedHead

WIDTHS = (*range(1, 11), 31, 32, 33)
PREFIXES = (64, 120, 127, 128, 1024, 4096, 8192, 32768, 131072)


def direct(q, k, v, scale):
    return mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask="causal" if q.shape[2] > 1 else None
    )


class PreviousReader(UnifiedHead):
    """Negative control with the old one-head kernel geometry."""

    attention = staticmethod(direct)


def compare(q, k, v, fn):
    return mx.concatenate(
        [
            fn(
                q[:, h * GROUP : (h + 1) * GROUP],
                k[:, h : h + 1],
                v[:, h : h + 1],
                128**-0.5,
            )
            for h in range(2)
        ],
        axis=1,
    )


def sweep(prefixes=PREFIXES, widths=WIDTHS):
    rng = np.random.default_rng(833)

    def sample(h, n):
        return mx.array(rng.standard_normal((1, h, n, 128), dtype=np.float32)).astype(
            mx.bfloat16
        )

    for n in prefixes:
        k, v = sample(2, n + max(widths)), sample(2, n + max(widths))
        mx.eval(k, v)
        for length in widths:
            q = sample(12, length)
            args = (q, k[:, :, : n + length], v[:, :, : n + length])
            wide = raw(direct(*args, 128**-0.5))
            changes = [
                int(np.count_nonzero(wide != raw(compare(*args, fn))))
                for fn in (direct, group_attention)
            ]
            yield {
                "prefix": n,
                "width": length,
                "values": wide.size,
                "old_unequal": changes[0],
                "fixed_unequal": changes[1],
            }


def stock(model, output, ids, queries, hashes):
    """Rerun the scalar prefix in stock 512-token blocks. No candidate KV is loaded."""
    chunks = embed_all(model, ids)
    branches = [
        [output.embed_tokens(mx.array(row, dtype=mx.int32)[None])] for row in queries
    ]
    for i in range(LAYERS):
        block = decoder(model, i)
        cache = KVCache()
        pass_rows(block, cache, chunks)
        if [
            tensor_signature(x, len(ids)) for x in (cache.keys, cache.values)
        ] != hashes[i]:
            raise ValueError("Full-width prefix has changed")
        check_branches(block, cache, len(ids), branches)
        del block, cache
    return [measure(output, output.norm(h)) for (h,) in branches]


def packed(model, output, store, queries, reader):
    view = LayerView(store, store.size)
    caches = [[ForkLayer(view, i, store.size) for i in range(LAYERS)] for _ in queries]
    scratch = reader(store.size + max(map(len, queries)))
    states = hidden_step(model, output, view, caches, queries, LAYERS, scratch=scratch)
    return [measure(output, output.norm(h)) for h in states]


def run(a):
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    cases = list(sweep())
    print(
        "kernel mismatches",
        sum(x["old_unequal"] for x in cases),
        sum(x["fixed_unequal"] for x in cases),
        flush=True,
    )
    mx.clear_cache()
    control = json.loads(a.control.read_bytes())
    build = json.loads(a.build.read_bytes())
    if (
        control["identity"]["tokens"] != 2048
        or control["build_sha256"] != digest(a.build)
        or digest(a.directory / "packed.json") != build["manifest_sha256"]
    ):
        raise ValueError("Expected the verified two-segment control")
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    tape, ids = prepare(tok, 2048)
    info = identity(a.model, tape, ids)
    if (
        build["identity"] != info
        or digest(a.directory / "history.qbc") != info["tape_sha256"]
    ):
        raise ValueError("History mismatch")
    hashes = control_hashes(control, info, settings(a.model))
    output = head(a.model)
    # Two independent offsets from the existing test corpus. Compare all
    # hidden rows and the full next-token logits at the end of each query.
    probes = [(off, width) for off in (0, 1024) for width in WIDTHS]
    queries = [ids[off : off + width].tolist() for off, width in probes]
    baseline = stock(a.model, output, ids, queries, hashes)
    store = PackedArchive(a.directory, info)
    previous = packed(a.model, output, store, queries, PreviousReader)
    fixed = packed(a.model, output, store, queries, UnifiedHead)
    if store.packed_read != 2 * store.packed_bytes:
        raise ValueError("Expected two separate packed passes")
    rows = [
        {"offset": off, "width": n, "stock": ref, "old": old, "fixed": new}
        for (off, n), ref, old, new in zip(
            probes, baseline, previous, fixed, strict=True
        )
    ]
    return {
        "identity": info,
        "context": settings(a.model),
        "control_sha256": digest(a.control),
        "build_sha256": digest(a.build),
        "kernels": cases,
        "prompts": rows,
        "layers": LAYERS,
        "passed": all(x["fixed_unequal"] == 0 for x in cases) and fixed == baseline,
        "seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "directory", "control", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Choose a fresh report path")
    report = run(a)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(
        "matched before",
        sum(r["stock"] == r["old"] for r in report["prompts"]),
        "after",
        sum(r["stock"] == r["fixed"] for r in report["prompts"]),
        flush=True,
    )
    if not report["passed"]:
        raise SystemExit(1)
