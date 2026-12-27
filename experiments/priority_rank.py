"""Compute proposal priorities in batches on Apple Silicon.

These two kernels only choose rows for approximate drafts. Grouping FP32
sums differently can change that choice, so never use them to score or
release a prediction. Verification still reads every historical position.
"""

from functools import lru_cache

import mlx.core as mx

BATCH = 48
TILE = 1024


@lru_cache(None)
def _kernels():
    # One SIMD group computes log(sum(exp(score))) per 1024 keys. Using
    # logsumexp again over those groups normalizes each query separately.
    partial = mx.fast.metal_kernel(
        name="proposal_norm",
        input_names=["x"],
        output_names=["lse"],
        source="""
        uint lane=thread_position_in_grid.x;
        uint block=thread_position_in_grid.y;
        uint q=thread_position_in_grid.z;
        uint width=x_shape[1]>>2;
        uint at=block*256+lane;
        float4 scores[8];
        float4 peak=-FLT_MAX;
        #pragma clang loop unroll(full)
        for(uint i=0;i<8;i++) {
            uint j=at+i*32;
            float4 v=j<width ? float4(((const device bfloat4*)x)[q*width+j])*0.08838834764831845f : float4(-FLT_MAX);
            scores[i]=v;
            peak=max(peak,v);
        }
        float hi=simd_max(max(max(peak.x,peak.y),max(peak.z,peak.w)));
        float4 z=0.f;
        #pragma clang loop unroll(full)
        for(uint i=0;i<8;i++) z+=fast::exp(scores[i]-hi);
        float total=simd_sum((z.x+z.y)+(z.z+z.w));
        if(lane==0)lse[q*((width+255)/256)+block]=hi+metal::log(total);
        """,
        compile_options={"math_mode": "safe"},
    )
    # The probability matrix would be ~400 MB in FP32 for a batch at 2M.
    # Reduce directly into the running rank instead of materializing it.
    accumulate = mx.fast.metal_kernel(
        name="proposal_importance",
        input_names=["x", "lse", "old"],
        output_names=["sums"],
        source="""
        uint j=thread_position_in_grid.x;
        uint w=x_shape[1]>>2;
        if(j>=w)return;
        float4 v=float4(old[j*4],old[j*4+1],old[j*4+2],old[j*4+3]);
        #pragma clang loop unroll_count(4)
        for(uint r=0;r<uint(x_shape[0]);r++){
            float4 a=float4(((const device bfloat4*)x)[r*w+j])*0.08838834764831845f;
            v+=fast::exp(a-lse[r]);
        }
        ((device float4*)sums)[j]=v;
        """,
        compile_options={"math_mode": "safe"},
    )
    return partial, accumulate


def fused_mass(keys, queries, rope, *, window=8):
    """Average the same three sets of pilot queries as projected_mass."""
    if not (
        keys.ndim == 2
        and keys.shape[1] == 128
        and 0 < keys.shape[0] <= 2**21
        and keys.shape[0] % 4 == 0
        and queries.ndim == 4
        and queries.shape[:2] == (1, 6)
        and queries.shape[2] > 0
        and queries.shape[3] == 128
        and queries.dtype == keys.dtype == mx.bfloat16
    ):
        raise ValueError("Expected BF16 Qwen queries and complete groups of four keys")
    if window not in (8, 24):
        raise ValueError("Expected eight or 24 proposal queries per head")
    focus = queries[0, :, -window:, :]
    shifted = (focus, rope(focus, offset=4), rope(focus, offset=16))
    qs = mx.concatenate([t.reshape(-1, 128) for t in shifted])
    n = keys.shape[0]
    tiles = (n + TILE - 1) // TILE
    partial, accumulate = _kernels()
    rank = mx.zeros((n,), mx.float32)
    for j in range(0, len(qs), BATCH):
        x = qs[j : j + BATCH] @ keys.T
        group = x.shape[0]
        lse = partial(
            inputs=[x],
            grid=(32, tiles, group),
            threadgroup=(32, 1, 1),
            output_shapes=[(group, tiles)],
            output_dtypes=[mx.float32],
        )[0]
        norm = mx.logsumexp(lse, axis=1)
        rank = accumulate(
            inputs=[x, norm, rank],
            grid=(n // 4, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n,)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(rank)
        del x, lse, norm
    return rank / len(qs)
