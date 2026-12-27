"""Batched single-token arithmetic for the Qwen2.5-1.5B MLX verifier.

The 32-lane matrix reduction and two-pass attention geometry follow the
MLX 0.32.5 one-token path on the tested M5. A stock batched call can choose
different reductions. Treat parity on any new backend as unverified.
"""

import os
from functools import lru_cache

import mlx.core as mx
from mlx_lm.models.activations import swiglu


def check_backend():
    if (
        mx.__version__ != "0.32.5"
        or mx.device_info().get("architecture") != "applegpu_g17g"
        or int(os.getenv("MLX_SDPA_BLOCKS", "0")) not in (0, 64)
    ):
        raise RuntimeError(
            "Use the ordinary BranchReader outside the audited MLX setup"
        )


@lru_cache(None)
def matrix_kernel():
    return mx.fast.metal_kernel(
        name="parallel_gemv_preserve",
        input_names=["vectors", "matrix", "bias"],
        output_names=["dst"],
        compile_options={"math_mode": "safe"},
        source="""
      const uint tx=thread_position_in_grid.x;
      const uint lane=tx & 31;
      const uint top=(tx/32)*TM;
      const uint cols=matrix_shape[1];
      const uint outputs=matrix_shape[0];
      float acc[WIDTH][TM]={};
      const device bfloat4 *mat=(const device bfloat4*)matrix;
      const device bfloat4 *xs=(const device bfloat4*)vectors;
      // Load four adjacent elements per lane. Reuse each weight
      // across independent input rows without reordering their sums.
      const uint stride=cols/4;
      for(uint i=lane; i<stride; i+=32){
         float4 v[WIDTH];
         #pragma clang loop unroll(full)
         for (uint t=0;t<WIDTH;++t) v[t]=float4(xs[t*stride+i]);
         #pragma clang loop unroll(full)
         for(uint r=0;r<TM;++r){
             const float4 w=float4(mat[(top+r)*stride+i]);
             #pragma clang loop unroll(full)
             for (uint t=0;t<WIDTH;++t){
                 #pragma clang loop unroll(full)
                 for (uint c=0;c<4;++c) acc[t][r]+=v[t][c]*w[c];
             }
         }
      }
      #pragma clang loop unroll(full)
      for (uint t=0;t<WIDTH;++t){
          #pragma clang loop unroll(full)
          for(uint r=0;r<TM;++r){
              float x=acc[t][r];
              #pragma clang loop unroll(full)
              for(ushort j=16; j>0;j>>=1) x+=simd_shuffle_down(x,j);
              if(lane==0){
                  if(HAS_BIAS) x+=float(bias[top+r]);
                  dst[t*outputs+top+r]=bfloat(x);
              }
          }
      }
      """,
    )


def project_rows(x, layer):
    """Use the same dot-product ordering for each one-token candidate."""
    w = layer.weight
    if (
        x.ndim != 2
        or w.ndim != 2
        or x.dtype != mx.bfloat16
        or w.dtype != mx.bfloat16
        or not 1 <= x.shape[0] <= 16
        or x.shape[1] != w.shape[1]
        or w.shape
        not in ((256, 1536), (1536, 1536), (8960, 1536), (1536, 8960), (151936, 1536))
    ):
        raise ValueError("Expected 1–16 BF16 rows and a Qwen projection")
    height = w.shape[0]
    width = x.shape[0]
    bias = "bias" in layer
    if bias and (layer.bias.shape != (height,) or layer.bias.dtype != x.dtype):
        raise ValueError("Expected one BF16 bias per output")
    tile = 4 if width < 6 else 2 if width < 10 else 1
    return matrix_kernel()(
        inputs=[x, w, layer.bias if bias else x],
        grid=(height // tile * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(width, height)],
        output_dtypes=[x.dtype],
        template=[("WIDTH", width), ("TM", tile), ("HAS_BIAS", bias)],
    )[0]


@lru_cache(None)
def vector_kernels():
    partial = mx.fast.metal_kernel(
        name="branch_team",
        input_names=["query", "keys", "values", "priv_k", "priv_v", "lens"],
        output_names=["pieces", "sums", "maxima"],
        compile_options={"math_mode": "safe"},
        source="""
      uint lane=thread_position_in_grid.x;
      uint slot=thread_position_in_grid.y;
      // One SIMD group shares a single K/V load across six query heads.
      uint branch=thread_position_in_grid.z;
      uint query_id=thread_position_in_grid.z*BUNDLE;
      uint n=keys_shape[0];
      uint a=priv_k_shape[1];
      float4 qs[BUNDLE],accum[BUNDLE]={};
      float highs[BUNDLE],totals[BUNDLE]={};
      #pragma clang loop unroll(full)
      for(uint b=0;b<BUNDLE;b++){
          qs[b]=float4(((const device bfloat4*)query)[32*(query_id+b)+lane])*0.08838834764831845f;
          highs[b]=-FLT_MAX;
      }
      // The suffix is private to this row. Continue each stripe at
      // its original offset, even when n is not a multiple of 64.
      uint private_end=min(uint(lens[branch]),a);
      uint t=slot;
      for (uint section=0;section<2;section++){
          const device bfloat4* kp= (const device bfloat4*)(section==0? keys: priv_k+branch*a*128);
          const device bfloat4* vp= (const device bfloat4*)(section==0? values: priv_v+branch*a*128);
          uint limit=section==0?n:private_end;
          #pragma clang loop unroll_count(4)
          for(;t<limit;t+=STRIPES){
              float4 k=float4(kp[32*t+lane]);
              float4 v=float4(vp[32*t+lane]);
              #pragma clang loop unroll(full)
              for(uint b=0;b<BUNDLE;b++){
                 float score=0;
                 #pragma clang loop unroll(full)
                 for (uint p=0;p<4;++p) score+=qs[b][p]*k[p];
                 score=simd_sum(score);
                 float high2=max(highs[b],score);
                 float f=fast::exp(highs[b]-high2);
                 float w=fast::exp(score-high2);
                 accum[b]=accum[b]*f+w*v;
                 totals[b]=totals[b]*f+w;
                 highs[b]=high2;
              }
          }
          t-=limit;
      }
      #pragma clang loop unroll(full)
      for(uint b=0;b<BUNDLE;b++){
          uint index=(query_id+b)*STRIPES+slot;
          if(lane==0){
              sums[index]=totals[b];
              maxima[index]=highs[b];
          }
          ((device bfloat4*)pieces)[32*index+lane]=bfloat4(accum[b]);
      }
      """,
    )
    finish = mx.fast.metal_kernel(
        name="branch_normalize",
        input_names=["pieces", "sums", "maxima"],
        output_names=["answer"],
        compile_options={"math_mode": "safe"},
        source="""
      uint lane=thread_position_in_grid.x;
      uint col=thread_position_in_grid.y;
      uint row=thread_position_in_grid.z;
      // Each lane normalizes its pair of stripes, then a SIMD sum
      // combines all 32 lanes for four output dimensions.
      uint i=row*STRIPES+lane;
      float high=-FLT_MAX;
      #pragma clang loop unroll(full)
      for (uint j=0;j<STRIPES;j+=32) high=max(high,maxima[i+j]);
      high=simd_max(high);
      float total=0;
      float4 val=0;
      #pragma clang loop unroll(full)
      for (uint j=0;j<STRIPES;j+=32){
         float f=fast::exp(maxima[i+j]-high);
         total+=f*sums[i+j];
         float4 v=float4(((const device bfloat4 *)pieces)[(i+j)*32+col]);
         val+=f*v;
      }
      total=simd_sum(total);
      val=simd_sum(val);
      if(lane==0) ((device bfloat4*)answer)[row*32+col]=bfloat4(val/total);
      """,
    )
    return partial, finish


def attention_rows(q, k, v, tk, tv, lengths):
    """Share the prefix. Compute each row against its own causal continuation."""
    width = q.shape[0]
    if (
        not 1 <= width <= 16
        or q.shape != (width, 6, 128)
        or k.ndim != 2
        or k.shape != v.shape
        or k.shape[1] != 128
        or not 4096 <= k.shape[0] <= 2**22
        or tk.ndim != 3
        or tk.shape != tv.shape
        or tk.shape[0] != width
        or tk.shape[2] != 128
        or not 1 <= tk.shape[1] <= 512
        or any(a.dtype != mx.bfloat16 for a in (q, k, v, tk, tv))
        or len(lengths) != width
        or not all(0 < r <= tk.shape[1] for r in lengths)
    ):
        raise ValueError("Invalid Qwen prefix, candidate or private tail")
    first, finish = vector_kernels()
    stripes = 64
    args = [("STRIPES", stripes)]
    partial = first(
        inputs=[q, k, v, tk, tv, mx.array(lengths, dtype=mx.int32)],
        grid=(32, stripes, width),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (width, 6, stripes, 128),
            (width, 6, stripes),
            (width, 6, stripes),
        ],
        output_dtypes=[q.dtype, mx.float32, mx.float32],
        template=args + [("BUNDLE", 6)],
    )
    return finish(
        inputs=partial,
        grid=(32, 32, width * 6),
        threadgroup=(32, 4, 1),
        output_shapes=[(width, 6, 128)],
        output_dtypes=[q.dtype],
        template=args,
    )[0]


def qkv_rows(x, block, offset):
    w = x.shape[0]
    a = block.self_attn
    norm = block.input_layernorm(x)

    def rope(t):
        return a.rope(project_rows(norm, t).reshape(w, -1, 1, 128), offset=offset)[
            :, :, 0, :
        ]

    return (
        rope(a.q_proj),
        rope(a.k_proj),
        project_rows(norm, a.v_proj).reshape(w, 2, 128),
    )


def finish_rows(x, y, b):
    h = x + project_rows(y.reshape(x.shape), b.self_attn.o_proj)
    z = b.post_attention_layernorm(h)
    mlp = b.mlp
    return h + project_rows(
        swiglu(project_rows(z, mlp.gate_proj), project_rows(z, mlp.up_proj)),
        mlp.down_proj,
    )
