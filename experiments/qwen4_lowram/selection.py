"""Exact top-k pruning for aligned Qwen4 text prefill on MLX."""

import math
from types import SimpleNamespace

import mlx.core as mx


def group_topk(scores, k=512, group=16):
    """Keep groups of k winning maxima, then rank the contained keys.

    A discarded group cannot hold a winner. At least k distinct elements
    beat its maximum. For ties MLX 0.32.5 keeps later indices in the upper
    partition. Groups are contiguous and sorted back into chronological
    order before the second partition to preserve that same tie order.
    """
    batch, n, width = scores.shape
    if width < k * group * 2:
        return mx.argpartition(scores, kth=-k, axis=-1)[..., -k:]
    if pad := (-width) % group:
        scores = mx.pad(scores, [(0, 0), (0, 0), (0, pad)], constant_values=-mx.inf)
    rows = scores.reshape(batch, n, -1, group)
    maxima = mx.max(rows, axis=-1)
    chosen = mx.argpartition(maxima, kth=-k, axis=-1)[..., -k:]
    chosen = mx.sort(chosen, axis=-1)
    retained = mx.take_along_axis(rows, chosen[..., None], axis=2).reshape(batch, n, -1)
    offsets = mx.argpartition(retained, kth=-k, axis=-1)[..., -k:]
    return (
        mx.take_along_axis(chosen, offsets // group, axis=-1) * group + offsets % group
    )


def text_select(indexer, qk, cache, positions, tile):
    """Use FP32 scores, causal ends and the standard complete-block summaries."""
    batch, n, _ = qk.shape
    start = cache.offset
    end = start + n
    d = indexer.head_dim
    heads = indexer.n_heads
    if (
        batch,
        n % 4,
        start % 4,
        d,
        heads,
        indexer.block_topk,
        indexer.compress_ratio,
    ) != (1, 0, 0, 128, 4, 512, 4) or start < 4096:
        raise ValueError("Only aligned Qwen4 text extensions can use grouped selection")
    if (
        cache.index_block_keys.shape != (1, 1, start // 4, d)
        or cache.index_block_ratio != 4
    ):
        raise ValueError("Stale QSA summaries")
    if positions is None:
        positions = indexer._default_position_ids(1, start, n)
    qk = qk.reshape(1, n, heads + 1, d)
    raw = qk[:, :, -1]
    cache.update_indexer(raw, positions)
    keys = (
        raw.reshape(1, n // 4, 4, d).astype(mx.float32).mean(axis=2).astype(raw.dtype)
    )
    pooled = indexer.k_layernorm(keys)[:, None]
    pooled = indexer._apply_rope(pooled, positions[..., ::4])
    cache.index_block_keys = mx.concatenate([cache.index_block_keys, pooled], axis=2)
    kt = cache.index_block_keys.astype(mx.float32).transpose(0, 1, 3, 2)
    queries = indexer.q_layernorm(qk[:, :, :heads]).transpose(0, 2, 1, 3)
    queries = indexer._apply_rope(queries, positions).astype(mx.float32)
    ends = mx.arange(start + 1, end + 1, dtype=mx.int32)[None]
    counts = ends // 4
    columns = mx.arange(end // 4, dtype=mx.int32)
    mx.eval(kt, queries, counts, columns)
    picks = []
    for a in range(0, n, tile):
        logits = queries[:, :, a : a + tile] @ kt
        scores = mx.sum(mx.maximum(logits, 0), axis=1) / math.sqrt(d)
        scores = mx.where(
            columns[None, None] < counts[:, a : a + tile, None], scores, -mx.inf
        )
        top = group_topk(scores).astype(mx.int32)
        mx.eval(top)
        picks.append(top)
        del scores, logits
    return SimpleNamespace(
        selected_blocks=mx.concatenate(picks, axis=1),
        query_ends=ends,
        complete_counts=counts,
        left_padding=mx.zeros((1,), dtype=mx.int32),
        key_len=end,
        zero_padding=True,
    )
