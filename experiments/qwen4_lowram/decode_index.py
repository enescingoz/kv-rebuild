"""Decode-time QSA scoring. Tested on MLX 0.32.5 and M5 only."""

from copy import copy
from functools import lru_cache
from types import SimpleNamespace

import mlx.core as mx

from .selection import group_topk


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="q4_qsa_score",
        input_names=["query", "keys"],
        output_names=["output"],
        source="""
    // One thread loads each pooled BF16 key. Up to two causal positions
    // reuse the same loads, with an independent FP32 reduction for each.
    uint row = thread_position_in_grid.x;
    uint N = keys_shape[2];
    const device bfloat4* k = (const device bfloat4*)(keys + row*128);
    float4 sums[ROWS] = {};
    #pragma clang loop unroll_count(2)
    for (uint d=0; d<128; d+=16) {
        float4 a=float4(k[d/4]), b=float4(k[d/4+1]);
        float4 c=float4(k[d/4+2]), e=float4(k[d/4+3]);
        #pragma clang loop unroll(full)
        for (uint r=0; r<ROWS; ++r) {
            const device float4* q = (const device float4*)query + r*128;
            sums[r] += (a.x*q[d]+a.y*q[d+1])+(c.x*q[d+8]+c.y*q[d+9]);
            sums[r] += (a.z*q[d+2]+a.w*q[d+3])+(c.z*q[d+10]+c.w*q[d+11]);
            sums[r] += (b.x*q[d+4]+b.y*q[d+5])+(e.x*q[d+12]+e.y*q[d+13]);
            sums[r] += (b.z*q[d+6]+b.w*q[d+7])+(e.z*q[d+14]+e.w*q[d+15]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint r=0; r<ROWS; ++r) {
        if (REDUCE) {
            // Match ReLU, MLX's four-head sum order and division by sqrt(128).
            float4 s=max(sums[r], float4(0.0f));
            output[r*N+row]=(((s.x+s.y)+s.z)+s.w)/11.313708498984761f;
        } else {
            for (uint h=0; h<4; ++h) output[(h*ROWS+r)*N+row]=sums[r][h];
        }
    }
    """,
        compile_options={"math_mode": "safe"},
    )


def dots(q, keys, *, reduce=False):
    """Per-head FP32 dot products, optionally reduced directly to QSA scores."""
    if (
        q.ndim != 4
        or q.shape[:2] != (1, 4)
        or q.shape[2] not in (1, 2)
        or q.shape[3] != 128
        or keys.ndim != 4
        or keys.dtype != mx.bfloat16
    ):
        raise ValueError(
            "Expected one or two positions with four queries and BF16 pooled keys"
        )
    rows, n = q.shape[2], keys.shape[2]
    if keys.shape != (1, 1, n, 128) or not 1024 <= n <= 262144:
        raise ValueError("Invalid pooled key extent")
    query = mx.contiguous(q.astype(mx.float32).transpose(0, 2, 3, 1))
    return _kernel()(
        inputs=[query, keys],
        template=[("ROWS", rows), ("REDUCE", reduce)],
        output_shapes=[(1, rows, n) if reduce else (1, 4, rows, n)],
        output_dtypes=[mx.float32],
        threadgroup=(128, 1, 1),
        grid=(n, 1, 1),
    )[0]


def ranked(q, keys, start):
    """Include complete four-token blocks only, including for row one of two."""
    end = start + q.shape[2]
    if keys.shape[2] != end // 4:
        raise ValueError("Incomplete pooled history")
    scores = dots(q, keys, reduce=True)
    if q.shape[2] == 2 and end % 4 == 0:
        # Only the second position can use this newly completed block.
        counts = mx.array([end // 4 - 1, end // 4], dtype=mx.int32)
        scores = mx.where(
            mx.arange(end // 4)[None, None, :] < counts[None, :, None], scores, -mx.inf
        )
    return group_topk(scores).astype(mx.int32)


def project_row(indexer, qk, cache, positions):
    """Unpadded, contiguous text with an existing pool of complete blocks."""
    start = cache.offset
    end = start + 1
    if qk.shape != (1, 1, 640) or cache.index_block_keys.shape != (
        1,
        1,
        start // 4,
        128,
    ):
        raise ValueError("Expected one projected row after an aligned index")
    if positions is None:
        positions = indexer._default_position_ids(1, start, 1)
    heads = qk.reshape(1, 1, 5, 128)
    query = indexer.q_layernorm(heads[:, :, :4]).transpose(0, 2, 1, 3)
    query = indexer._apply_rope(query, positions)
    tail, _ = cache.update_indexer(heads[:, :, 4], positions)
    if end % 4 == 0:
        four = tail[:, end - 4 : end].reshape(1, 1, 4, 128)
        pooled = mx.mean(four.astype(mx.float32), axis=2).astype(tail.dtype)
        norm = mx.expand_dims(indexer.k_layernorm(pooled), axis=1)
        rotated = indexer._apply_rope(norm, mx.array([[end - 4]], dtype=mx.int32))
        cache.index_block_keys = mx.concatenate(
            (cache.index_block_keys, rotated), axis=2
        )
    return query


def _one(indexer, qk, cache, positions):
    start = cache.offset
    end = start + 1
    count = end // 4
    query = project_row(indexer, qk, cache, positions)
    return SimpleNamespace(
        selected_blocks=ranked(query, cache.index_block_keys, start),
        query_ends=mx.array([[end]], dtype=mx.int32),
        complete_counts=mx.array([[count]], dtype=mx.int32),
        left_padding=mx.zeros((1,), dtype=mx.int32),
        key_len=end,
        zero_padding=True,
    )


def _check(got, expected, cache, other):
    for field in ("selected_blocks", "query_ends", "complete_counts", "left_padding"):
        if not mx.array_equal(getattr(got, field), getattr(expected, field)).item():
            raise ArithmeticError(f"QSA {field} mismatch at position {cache.offset}")
    if (cache.offset + 1) % 4 == 0 and not mx.array_equal(
        cache.index_block_keys.view(mx.uint16), other.index_block_keys.view(mx.uint16)
    ).item():
        raise ArithmeticError(f"QSA keys mismatch at position {cache.offset}")


def install(indexer, *, audit=False):
    """Change this instance only. SelectedCache appends by replacement, not in place."""
    from .reader import SelectedCache

    if (
        mx.__version__ != "0.32.5"
        or mx.device_info()["architecture"] != "applegpu_g17g"
    ):
        raise ValueError("Fused index scoring was tested only on M5 with MLX 0.32.5")
    if (
        indexer.n_heads,
        indexer.kv_heads,
        indexer.head_dim,
        indexer.compress_ratio,
        indexer.block_topk,
    ) != (4, 1, 128, 4, 512):
        raise ValueError("Unexpected index layout")
    stock = indexer.select_from_projected

    def select(qk, cache, position_ids):
        if qk.shape[1] != 1 or not isinstance(cache, SelectedCache):
            return stock(qk, cache, position_ids)
        if audit:
            other = copy(cache)
            expected = stock(qk, other, position_ids)
        result = _one(indexer, qk, cache, position_ids)
        if audit:
            _check(result, expected, cache, other)
        return result

    indexer.select_from_projected = select
