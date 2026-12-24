"""Use a sparse sample of the *historical* KV as a draft, then verify every step.

Only the verifier can emit tokens. Proposals see a handful of first positions
and the most recent prefix rows, with their original absolute rotary phases.
A wrong draft drops all affected states before the next prediction.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

from dense_archive import ForkLayer
from dense_batch import LayerView
from dense_draft import rollback, verified_length
from dense_heads import GROUP, project, split_step
from dense_reference import BLOCK, CONTEXT, QUESTIONS, digest, measure
from experiment import encode
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS
from packed_archive import HEAD_ROW, PackedArchive, segment_path
from packed_kv import read_range
from staged_dense import decoder, head
from unified_head import UnifiedHead


def intervals(n, sinks, recent):
    if n <= 0 or sinks < 0 or recent <= 0:
        raise ValueError("Invalid sparse prefix")
    if sinks + recent >= n:
        return [(0, n)]
    return ([(0, sinks)] if sinks else []) + [(n - recent, n)]


def sparse_tensor(store, i, key, ranges):
    n = sum(b - a for a, b in ranges)
    data = mx.zeros((1, 2, n, 128), dtype=mx.uint16)
    mx.eval(data)
    buf = memoryview(data).cast("B")
    written = 0
    for h in (0, 1):
        for lo, hi in ranges:
            if not 0 <= lo < hi <= store.size:
                raise ValueError("Sparse prefix out of bounds")
            for part in store.segments:
                at = part["start"]
                size = part["rows"]
                left, right = max(at, lo), min(at + size, hi)
                if left >= right:
                    continue
                end = written + (right - left) * HEAD_ROW
                path = segment_path(store.root, at, i, h, key)
                with path.open("rb", buffering=0) as f:
                    store.packed_read += read_range(
                        f, size * HEAD_ROW, (left - at) * HEAD_ROW, buf[written:end]
                    )
                written = end
    if written != len(buf):
        raise ValueError("Missing sparse cache rows")
    return data.view(mx.bfloat16)


class Proposal:
    def __init__(self, store, i, slices):
        self.offset = store.size
        self.state = tuple(sparse_tensor(store, i, k, slices) for k in ("k", "v"))
        mx.eval(self.state)

    def update_and_fetch(self, k, v):
        self.state = tuple(
            mx.concatenate([p, t], axis=2)
            for p, t in zip(self.state, (k, v), strict=True)
        )
        self.offset += k.shape[2]
        return self.state


def draft(path, output, store, query, ranges, count):
    caches = [Proposal(store, i, ranges) for i in range(LAYERS)]
    proposed = []
    for _ in range(count):
        ids = [proposed[-1]] if proposed else query
        h = output.embed_tokens(mx.array(ids, dtype=mx.int32)[None])
        for i, c in enumerate(caches):
            layer = decoder(path, i)
            h = layer(h, mask="causal" if len(ids) > 1 else None, cache=c)
            mx.eval(h, c.state)
            del layer
        token = mx.argmax(
            output.embed_tokens.as_linear(output.norm(h[:, -1:, :])), axis=-1
        )
        proposed.append(int(token.item()))
    return proposed


def verify_step(block, states, c, store, i, scratch):
    """One read per head. Each step uses the original single-step query shape."""
    a = block.self_attn
    projections = []
    for x in states:
        q = project(block, x, c)
        projections.append((q, c.tail))
    results = [[] for _ in states]
    for h in (0, 1):
        scratch.load(store, i, h, c.prefix)
        for j, (q, tail) in enumerate(projections):
            group = q[:, h * GROUP : (h + 1) * GROUP]
            results[j].append(scratch.attend(group, a.scale, c.prefix, tail))
    for j, pieces in enumerate(results):
        x = states[j]
        joined = mx.concatenate(pieces, axis=1).transpose(0, 2, 1, 3).reshape(x.shape)
        z = x + a.o_proj(joined)
        states[j] = z + block.mlp(block.post_attention_layernorm(z))
        mx.eval(states[j])


def predict(path, store, query, sinks, recent, steps):
    n = store.size
    start = perf_counter()
    before = store.packed_read
    before_raw = store.bytes_read
    output = head(path)
    ranges = intervals(n, sinks, recent)
    proposed = draft(path, output, store, query, ranges, steps - 1)
    mx.clear_cache()
    setup = perf_counter() - start
    proposal_reads = store.packed_read - before
    view = LayerView(store, n)
    caches = [ForkLayer(view, i, n) for i in range(LAYERS)]
    scratch = UnifiedHead(n + len(query) + steps - 1)
    states = [
        output.embed_tokens(mx.array(u, dtype=mx.int32)[None])
        for u in [query] + [[t] for t in proposed]
    ]
    for i, c in enumerate(caches):
        verify_step(decoder(path, i), states, c, store, i, scratch)
    scores = [measure(output, output.norm(x)) for x in states]
    keep = verified_length(scores, proposed)
    first = perf_counter() - start
    if keep < steps:
        scores = scores[:keep]
        rollback(caches, len(query) + keep - 1)
        while len(scores) < steps:
            scores.extend(
                split_step(
                    path,
                    output,
                    view,
                    [caches],
                    [[scores[-1]["token"]]],
                    scratch=scratch,
                )
            )
    elapsed = perf_counter() - start
    if store.bytes_read - before_raw != n * BYTES_PER_POSITION * (1 + steps - keep):
        raise ValueError("Unexpected verification read volume")
    return {
        "prefix": n,
        "input_tokens": len(query),
        "scores": scores,
        "first_s": first,
        "seconds": elapsed,
        "draft_s": setup,
        "accepted": keep - 1,
        "drafted": len(proposed),
        "sparse_bytes_read": proposal_reads,
        "packed_bytes_read": store.packed_read - before,
    }


def run(args):
    mx.set_cache_limit(8 << 20)
    build = json.loads(args.build.read_bytes())
    info = build["identity"]
    if digest(args.directory / "packed.json") != build["manifest_sha256"] or any(
        digest(args.model / name) != info[field]
        for name, field in (
            ("model.safetensors", "weights_sha256"),
            ("config.json", "config_sha256"),
        )
    ):
        raise ValueError("Wrong model or cache manifest")
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    start = perf_counter()
    store = PackedArchive(args.directory, info)
    opened = perf_counter() - start
    branches = []
    for j, text in enumerate(QUESTIONS):
        query = encode(tok, text)
        if len(query) + args.steps - 1 > BLOCK or (
            store.size + len(query) + args.steps - 1 > CONTEXT and not args.extrapolate
        ):
            raise ValueError("Use explicit extrapolation beyond the configured limit")
        row = predict(args.model, store, query, args.sinks, args.recent, args.steps)
        row["question"] = j
        branches.append(row)
        print(j, row["accepted"], round(row["seconds"], 2), flush=True)
    # No baseline token ID or score is available to the proposer.
    control = json.loads(args.reference.read_bytes())
    if (
        control["identity"] != info
        or control["build_sha256"] != digest(args.build)
        or not control.get("after_all_tokens")
        or control["method"] != "split"
    ):
        raise ValueError("Use a serial probe from the same build")
    for row, target in zip(branches, control["branches"], strict=True):
        if any(
            row[k] != target[k]
            for k in ("prefix", "input_tokens", "question", "scores")
        ):
            raise ValueError("Different greedy continuation or scores")
    return {
        "identity": info,
        "method": "sparse_draft",
        "build_sha256": digest(args.build),
        "reference_sha256": digest(args.reference),
        "sinks": args.sinks,
        "recent": args.recent,
        "branches": branches,
        "open_s": opened,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "passed": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("directory", "build", "reference", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--recent", type=int, default=2048)
    p.add_argument("--sinks", type=int, default=8)
    p.add_argument("--extrapolate", action="store_true")
    a = p.parse_args()
    if (
        not 2 <= a.steps <= 16
        or a.sinks < 0
        or a.recent < 1
        or a.recent + a.sinks > 16384
        or a.out.exists()
        or not a.out.parent.is_dir()
    ):
        p.error(
            "Use 2 to 16 steps, at most 16384 sparse positions and a new report path"
        )
    result = run(a)
    with a.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
