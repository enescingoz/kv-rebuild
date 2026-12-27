"""Construct a proposal cache from the actual prompt, never a target answer.

Approximation is allowed here. The full verifier reads the complete prefix
and all its arithmetic stays independent of these sampling corrections.
"""

from hashlib import sha256
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from dense_heads import project
from dense_reference import measure
from priority_rank import fused_mass
from unified_head import UnifiedHead


def projected_mass(keys, queries, rope, *, window=8):
    """Combine pilot queries at their actual and two shifted RoPE positions."""
    if window not in (8, 24):
        raise ValueError("Expected eight or 24 proposal queries per head")
    focus = queries[0, :, -window:, :]
    rank = mx.zeros((keys.shape[0],), mx.float32)
    for offset in (None, 4, 16):
        qs = focus if offset is None else rope(focus, offset=offset)
        weights = mx.zeros_like(rank)
        for i in range(0, qs.shape[1], 2):
            q = qs[:, i : i + 2, :].reshape(-1, 128)
            score = (q @ keys.T).astype(mx.float32)
            mass = mx.softmax(score * (128**-0.5), axis=-1, precise=True)
            weights = weights + mx.sum(mass, axis=0)
            mx.eval(weights)
        rank = rank + weights / (qs.shape[1] * 6)
        mx.eval(rank)
    return rank / 3


def priority_sample(weights, uniform, count):
    """Top priorities among the interior, with 64 fixed rows on either end.

    The K+1st priority estimates the clipping threshold. Store the logarithm
    of each retained row's inverse inclusion probability as a draft bias.
    Softmax on the resulting sample is still approximate.
    """
    w = weights.size
    if weights.shape != (w,) or uniform.shape != (w,) or not 128 < count <= w + 128:
        raise ValueError("Bad interior size or sample count")
    if count == w + 128:
        return mx.arange(count, dtype=mx.int32), mx.zeros((count,), mx.float32)
    b = count - 128
    importance = mx.power(weights + 0.001 / w, 0.5)
    rank = importance / mx.maximum(uniform, 1e-9)
    # No top-(b+1) item can be in a group whose maximum is below
    # b+1 other group maxima. This only reduces the selection workspace.
    if w > 262144 and w % 16 == 0 and b + 1 < 131072:
        groups = rank.reshape(-1, 16)
        size = min(groups.shape[0], max(b + 1, 16384))
        start = mx.argpartition(-mx.max(groups, axis=-1), size - 1)[:size].astype(
            mx.int32
        )
        live = mx.take(groups, start, axis=0).reshape(-1)
        pos = mx.argpartition(-live, b)[: b + 1].astype(mx.int32)
        loc = mx.take(start, pos // 16, axis=0) * 16 + pos % 16
    else:
        loc = mx.argpartition(-rank, b)[: b + 1].astype(mx.int32)
    keys = mx.take(rank, loc)
    order = mx.argsort(-keys)
    tau = keys[order[-1]]
    positions = mx.sort(mx.take(loc, order[:b]))
    bias = mx.log(mx.maximum(1, tau / mx.take(importance, positions)))
    ids = mx.concatenate([mx.arange(64), positions + 64, mx.arange(w + 64, w + 128)])
    correction = mx.concatenate([mx.zeros((64,)), bias, mx.zeros((64,))])
    return ids, correction


def retained_pair(values, query, rope, layer, head, *, factor=1, fused=False, window=8):
    k, v = values
    n = k.shape[0]
    budget = min(factor * (65536 if layer < 8 else 32768), n)
    if n == budget:
        slots = mx.arange(n, dtype=mx.int32)
        bias = mx.zeros((n,), mx.float32)
    else:
        rank = fused_mass if fused and n % 4 == 0 else projected_mass
        w = rank(k[64:-64], query, rope, window=window)
        rand = mx.random.uniform(
            shape=(n - 128,), key=mx.random.key(900 + 2 * layer + head)
        )
        slots, bias = priority_sample(w, rand, budget)
    pair = (mx.take(k, slots, axis=0), mx.take(v, slots, axis=0), bias)
    mx.eval(pair, slots)
    return pair, slots


def prepare(
    archive,
    model,
    ids,
    *,
    first_table=None,
    prefetch=None,
    factor=1,
    tracker=None,
    fused=False,
    window=8,
):
    """Compute the complete prompt once. Copy samples before scratch reuse."""
    n = archive.size
    scratch = UnifiedHead(n + len(ids)) if prefetch is None else prefetch
    cache = []
    h = model.embed_tokens(mx.array(ids, mx.int32)[None])
    bank = [None]
    signature = sha256()
    for layer, b in enumerate(model.layers):
        c = SimpleNamespace(tail=None, offset=n)
        q = project(b, h, c)
        results = []
        pairs = []
        for head in (0, 1):
            scratch.load(archive, layer, head, n)
            live = q[:, head * 6 : head * 6 + 6]
            y = scratch.attend(live, b.self_attn.scale, n, c.tail)
            results.append(y)
            live_head = scratch if prefetch is None else prefetch.live
            values = tuple(z[0, 0, :n].view(mx.bfloat16) for z in live_head.arrays)
            if not layer and first_table is not None:
                first_table.check(head, values)
            if layer:
                pair, slots = retained_pair(
                    values,
                    live,
                    b.self_attn.rope,
                    layer,
                    head,
                    factor=factor,
                    fused=fused,
                    window=window,
                )
                if tracker is not None:
                    tracker.remember(layer, head, slots, pair[2])
                signature.update(np.asarray(slots).astype("<i4").tobytes())
                pairs.append(pair)
                mx.synchronize()
        if layer:
            bank.append(
                tuple(mx.stack(x, axis=0)[None] for x in zip(*pairs, strict=True))
            )
            mx.eval(bank[-1])
        y = mx.concatenate(results, axis=1).transpose(0, 2, 1, 3)
        z = h + b.self_attn.o_proj(y.reshape(h.shape))
        h = z + b.mlp(b.post_attention_layernorm(z))
        mx.eval(h)
        cache.append(c)
    return measure(model, model.norm(h)), cache, bank, signature.hexdigest()
