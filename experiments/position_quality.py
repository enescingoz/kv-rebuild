"""Measure next-token quality with identical held-out blocks after increasing histories.

Each continuation sees only the true preceding tokens. The fresh comparison
uses the same 512 IDs starting at position zero. A separate original tail at
each segment boundary must match its saved prefill fingerprints.
"""

import argparse
import itertools
import json
import math
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache

from cone import Tape
from dense_archive import ForkLayer
from dense_batch import LayerView
from dense_heads import hidden_step
from dense_reference import BLOCK, CONTEXT, digest, identity, measure
from full_reference import pass_rows, settings
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS
from packed_archive import PackedArchive
from staged_dense import decoder, head
from unified_head import UnifiedHead


def metrics(projection, normalized, tokens):
    """Project in bounded tiles. Compare i to i+1, omitting the final logit."""
    count = len(tokens) - 1
    if count < 1 or normalized.shape[:2] != (1, count + 1):
        raise ValueError("Need a full aligned token block")
    loss = 0.0
    correct = 0
    for start in range(0, count, 32):
        end = min(count, start + 32)
        logits = projection(normalized[:, start:end])[0].astype(mx.float32)
        targets = mx.array(tokens[start + 1 : end + 1], dtype=mx.int32)
        observed = mx.take_along_axis(logits, targets[:, None], axis=-1).squeeze(-1)
        correct += int(mx.sum(mx.argmax(logits, axis=-1) == targets).item())
        loss += float(mx.sum(mx.logsumexp(logits, axis=-1) - observed).item())
    if not math.isfinite(loss):
        raise ValueError("Non-finite selection")
    return {"targets": count, "correct": correct, "mean_nll": loss / count}


def plan(tape, ends, offsets):
    if (
        not ends
        or sorted(set(ends)) != ends
        or any(n <= BLOCK or n % BLOCK for n in ends)
        or not offsets
        or any(x < ends[-1] or x + BLOCK > tape.size for x in offsets)
        or any(b - a < BLOCK for a, b in itertools.pairwise(offsets))
    ):
        raise ValueError("Keep held-out blocks disjoint and beyond all prefixes")
    cases = []
    for n in ends:
        cases.append((n - BLOCK, n - BLOCK, "original"))
    for offset in offsets:
        cases.extend((n, offset, "held_out") for n in ends)
    return cases


def reset(path, model, inputs):
    states = [
        model.embed_tokens(mx.array(tokens, dtype=mx.int32)[None]) for tokens in inputs
    ]
    mx.eval(states)
    for i in range(LAYERS):
        layer = decoder(path, i)
        for j, x in enumerate(states):
            rows = [x]
            pass_rows(layer, KVCache(), rows)
            states[j] = rows[0]
        del layer
    return states


def run(a):
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    build = json.loads(a.build.read_bytes())
    tape = Tape((a.directory / "history.qbc").read_bytes())
    n = build["tokens_verified"]
    ends = [s["end"] for s in build["segments"]]
    cases = plan(tape, ends, a.offsets)
    if (
        tape.size != build["target_tokens"]
        or ends[-1] != n
        or digest(a.directory / "packed.json") != build["manifest_sha256"]
        or (n + BLOCK > CONTEXT and not a.extrapolate)
    ):
        raise ValueError("Check cache identity and positions")
    ids = tape.read(0, n)
    info = identity(a.model, Tape.build([ids]), ids)
    if info != build["identity"]:
        raise ValueError("Model or history mismatch")
    cfg = settings(a.model)
    store = PackedArchive(a.directory, info)
    model = head(a.model)
    view = LayerView(store, n)
    toks = {p: tape.read(p, p + BLOCK).tolist() for _, p, _ in cases}
    fresh = reset(a.model, model, list(toks.values()))
    baseline = {}
    for off, x in zip(toks, fresh, strict=True):
        baseline[off] = metrics(model.embed_tokens.as_linear, model.norm(x), toks[off])
    del fresh
    mx.clear_cache()
    branches = [[ForkLayer(view, i, p) for i in range(LAYERS)] for p, _, _ in cases]
    states = hidden_step(
        a.model,
        model,
        view,
        branches,
        [toks[p] for _, p, _ in cases],
        LAYERS,
        scratch=UnifiedHead(n + BLOCK),
    )
    if (
        store.bytes_read != n * BYTES_PER_POSITION
        or store.packed_read != store.packed_bytes
    ):
        raise ValueError("Expected a single packed pass after opening")
    del branches
    mx.clear_cache()
    last = {s["end"]: s["last"] for s in build["segments"]}
    results = []
    for (prefix, off, kind), state in zip(cases, states, strict=True):
        h = model.norm(state)
        signature = measure(model, h)
        if kind == "original" and signature != last[prefix + BLOCK]:
            raise ValueError("Original tail failed prefill check")
        results.append(
            {
                "prefix": prefix,
                "offset": off,
                "kind": kind,
                "scores": signature,
                "block_sha256": sha256(
                    np.asarray(toks[off], dtype="<u4").tobytes()
                ).hexdigest(),
                "reset": baseline[off],
                "history": metrics(model.embed_tokens.as_linear, h, toks[off]),
            }
        )
    return {
        "identity": info,
        "context": cfg,
        "extrapolated": n + BLOCK > CONTEXT,
        "build_sha256": digest(a.build),
        "history_sha256": digest(a.directory / "history.qbc"),
        "packed_bytes_read": store.packed_read,
        "cases": results,
        "elapsed_s": perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("directory", "build", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--extrapolate", action="store_true")
    p.add_argument("--offsets", type=int, nargs="+", required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Use a fresh output path")
    result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(len(result["cases"]), "blocks", result["peak_mlx_bytes"])
