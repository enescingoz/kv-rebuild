"""Optional single-position QSA index scoring for MLX 0.32.5 on M5.

The reference expands all BF16 keys to FP32 before a four-row matmul. Read
the same keys directly and compute all four scores per key. A different
summation order can flip a choice at the cutoff. Keep the stock multi-row
path and allow side-by-side verification for the entire generated suffix.
"""

import math
from copy import copy
from functools import lru_cache
from types import SimpleNamespace

import mlx.core as mx

from .selection import group_topk


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="q4_qsa_fp32_dot",
        input_names=["query", "keys"],
        output_names=["output"],
        source="""
    // Four query heads per key. Keep MLX's order of the FP32 pair reductions.
    uint row = thread_position_in_grid.x;
    uint N = keys_shape[2];
    const device float4* q=(const device float4*)query;
    const device bfloat4* k=(const device bfloat4*)(keys+row*128);
    float4 score=0.0f;
    #pragma clang loop unroll_count(2)
    for(uint d=0;d<128;d+=16){
        float4 a=float4(k[d/4]), b=float4(k[d/4+1]);
        float4 c=float4(k[d/4+2]), e=float4(k[d/4+3]);
        score += (a.x*q[d]+a.y*q[d+1])+(c.x*q[d+8]+c.y*q[d+9]);
        score += (a.z*q[d+2]+a.w*q[d+3])+(c.z*q[d+10]+c.w*q[d+11]);
        score += (b.x*q[d+4]+b.y*q[d+5])+(e.x*q[d+12]+e.y*q[d+13]);
        score += (b.z*q[d+6]+b.w*q[d+7])+(e.z*q[d+14]+e.w*q[d+15]);
    }
    output[row]=score.x;
    output[N+row]=score.y;
    output[2*N+row]=score.z;
    output[3*N+row]=score.w;
    """,
        compile_options={"math_mode": "safe"},
    )


def dots(q, keys):
    """Compute (1,4,1,128) @ (1,1,128,N) in the tested arithmetic order."""
    if q.shape != (1, 4, 1, 128) or len(keys.shape) != 4 or keys.dtype != mx.bfloat16:
        raise ValueError("Expected four queries and BF16 pooled keys")
    n = keys.shape[2]
    if keys.shape != (1, 1, n, 128) or not 1024 <= n <= 262144:
        raise ValueError("Invalid pooled key extent")
    query = mx.contiguous(q.astype(mx.float32).reshape(4, 128).T)
    return _kernel()(
        inputs=[query, keys],
        output_shapes=[(1, 4, 1, n)],
        output_dtypes=[mx.float32],
        threadgroup=(128, 1, 1),
        grid=(n, 1, 1),
    )[0]


def _one(indexer, qk, cache, positions):
    """Unpadded, contiguous text with an existing pool of complete blocks."""
    start = cache.offset
    end = start + 1
    count = end // 4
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
    logits = dots(query, cache.index_block_keys)
    scores = mx.sum(mx.maximum(logits, 0), axis=1) / math.sqrt(128)
    return SimpleNamespace(
        selected_blocks=group_topk(scores).astype(mx.int32),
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
