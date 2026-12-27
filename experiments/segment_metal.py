"""Preserve one-token MLX arithmetic across independent disk segments."""

from functools import lru_cache

import mlx.core as mx

from grouped_metal import vector_kernels


@lru_cache(None)
def kernel(first, final, coalesce, single_exp):
    body = """
    const uint i=thread_position_in_grid.x;
    const uint p=thread_position_in_grid.y;
    const uint r=thread_position_in_grid.z;
    const uint index=r*6;
    const uint segment=keys_shape[0];
    const uint ext=tk_shape[1];
    float4 q[GROUPS],acc[GROUPS];
    float total[GROUPS],high[GROUPS];
    #pragma clang loop unroll(full)
    for(uint g=0;g<GROUPS;++g){
        uint row=index+g, cell=row*64+p;
        q[g]=float4(((const device bfloat4*)query)[row*32+i])*0.08838834764831845f;
        INITIAL
    }
    uint j=p;
    #pragma clang loop unroll_count(4)
    for(;j<segment;j+=64){
        float4 k=float4(((const device bfloat4*)keys)[32*j+i]);
        float4 v=float4(((const device bfloat4*)values)[32*j+i]);
        ADD
    }
    FINISH
    #pragma clang loop unroll(full)
    for(uint g=0;g<GROUPS;++g){
        uint cell=(index+g)*64+p;
        if(i==0){
            outtotal[cell]=total[g];
            outhigh[cell]=high[g];
        }
        ((device OUTTYPE*)outacc)[cell*32+i]=OUTTYPE(acc[g]);
    }
    """
    source = """
      #pragma clang loop unroll(full)
      for(uint g=0;g<GROUPS;++g){
          float score=0.0f;
          #pragma clang loop unroll(full)
          for(uint el=0;el<4;++el)score+=q[g][el]*k[el];
          score=simd_sum(score);
          float next=max(score,high[g]);
          float prevScale=fast::exp(high[g]-next);
          float newScale=fast::exp(score-next);
          acc[g]=acc[g]*prevScale+v*newScale;
          total[g]=total[g]*prevScale+newScale;
          high[g]=next;
      }
    """
    # For finite scores one of the two scale factors is always exp(0).
    # Keep the accumulator update untouched, including its rounding order.
    if single_exp:
        source = source.replace(
            "float prevScale=fast::exp(high[g]-next);",
            "float step=fast::exp(-abs(high[g]-score));"
            "float prevScale=score>high[g]?step:1.0f;",
        ).replace(
            "float newScale=fast::exp(score-next);",
            "float newScale=score>high[g]?1.0f:step;",
        )
    initial = (
        "acc[g]=float4(0.f);total[g]=0.f;high[g]=-FLT_MAX;"
        if first
        else """
       acc[g]=((const device float4*)oldacc)[cell*32+i];
       high[g]=oldhigh[cell];
       total[g]=oldtotal[cell];
    """
    )
    finish = (
        """
    for(j-=segment;j<min(ext,uint(max(0,end[r])));j+=64){
        uint pt=(r*ext+j)*32+i;
        float4 k=float4(((const device bfloat4*)tk)[pt]);
        float4 v=float4(((const device bfloat4*)tv)[pt]);
        ADD
    }
    """
        if final
        else ""
    )
    body = (
        body.replace("FINISH", finish)
        .replace("INITIAL", initial)
        .replace("ADD", source)
    )
    body = body.replace("OUTTYPE", "bfloat4" if final else "float4")
    # Put neighboring candidates on the same stripe for better reuse of
    # the keys and values. A SIMD group still processes a single candidate.
    if coalesce:
        body = body.replace(
            "uint p=thread_position_in_grid.y;", "uint p=thread_position_in_grid.z;"
        ).replace(
            "uint r=thread_position_in_grid.z;", "uint r=thread_position_in_grid.y;"
        )
    inputs = ["query", "keys", "values", "tk", "tv", "end"]
    if not first:
        inputs += ["oldacc", "oldtotal", "oldhigh"]
    return mx.fast.metal_kernel(
        name=f"sdpa_carry_{int(first)}_{int(final)}_{int(coalesce)}_{int(single_exp)}",
        input_names=inputs,
        output_names=["outacc", "outtotal", "outhigh"],
        source=body,
        compile_options={"math_mode": "safe"},
    )


def feed(q, k, v, tk, tv, lengths, state, final, *, coalesce=False, single_exp=False):
    """Continue the stock stripe sums. Round to BF16 only on the last piece.

    Every nonfinal chunk starts and ends on a 64-position boundary. Each
    partial sum therefore continues on the same lane in the next dispatch.
    """
    w = q.shape[0]
    if not (
        1 <= w <= 32
        and q.shape == (w, 6, 128)
        and k.shape == v.shape
        and k.ndim == 2
        and k.shape[1] == 128
        and 0 < k.shape[0] <= 2**21
        and (final or k.shape[0] % 64 == 0)
        and tk.ndim == 3
        and tk.shape == tv.shape
        and tk.shape[0] == w
        and tk.shape[2] == 128
        and 0 < tk.shape[1] <= 512
        and lengths.shape == (w,)
        and lengths.dtype == mx.int32
        and all(x.dtype == mx.bfloat16 for x in (q, k, v, tk, tv))
    ):
        raise ValueError("Invalid verification chunk or candidate suffix")
    if state is not None and (
        len(state) != 3
        or any(
            v.dtype != mx.float32 or v.shape != shape
            for v, shape in zip(
                state, ((w, 6, 64, 128), (w, 6, 64), (w, 6, 64)), strict=True
            )
        )
    ):
        raise ValueError("Invalid attention partials")

    first = state is None
    fn = kernel(first, final, coalesce, single_exp)
    args = [q, k, v, tk, tv, lengths]
    if not first:
        args.extend(state)
    s = fn(
        inputs=args,
        grid=(32, w, 64) if coalesce else (32, 64, w),
        threadgroup=(32, 2 if coalesce and w % 2 == 0 else 1, 1),
        output_shapes=[(w, 6, 64, 128), (w, 6, 64), (w, 6, 64)],
        output_dtypes=[q.dtype if final else mx.float32, mx.float32, mx.float32],
        template=[("GROUPS", 6)],
    )
    if not final:
        return s
    return vector_kernels()[1](
        inputs=s,
        grid=(32, 32, w * 6),
        threadgroup=(32, 4, 1),
        output_shapes=[(w, 6, 128)],
        output_dtypes=[q.dtype],
        template=[("STRIPES", 64)],
    )[0]


TILE = 16_384
TILE_CHOICES = (TILE, 65_536, 131_072)


def feed_tiles(
    q, k, v, tk, tv, lengths, state, final, *, single_exp=False, tile_rows=TILE
):
    """Separate the disk read size from the GPU working set.

    Each tile is an independent launch. MLX evaluates the chain once per
    disk segment, after all tiles have been queued. Use one final rounding
    only, even when the last segment ends partway through a tile.
    """
    if k.ndim != 2 or not 0 < k.shape[0] <= 2**21 or k.shape != v.shape:
        raise ValueError("Missing or mismatched KV tile")
    if tile_rows not in TILE_CHOICES:
        raise ValueError("Unsupported Metal tile length")
    for start in range(0, k.shape[0], tile_rows):
        end = min(start + tile_rows, k.shape[0])
        state = feed(
            q,
            k[start:end],
            v[start:end],
            tk,
            tv,
            lengths,
            state,
            final and end == k.shape[0],
            coalesce=True,
            single_exp=single_exp,
        )
    return state
