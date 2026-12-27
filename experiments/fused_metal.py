"""Read lossless Qwen KV directly inside two-head, causal Metal attention.

The cached prefix has two heads with six queries each. A SIMD group
reconstructs 128 BF16 elements in registers for the current key/value and
applies them to several queries. No expanded history is written to RAM.
"""

from functools import lru_cache

import mlx.core as mx

from grouped_metal import vector_kernels


def load_values(name, packed):
    if not packed:
        return f"float4 {name}=float4(((const device bfloat4*){name}data)[elem]);"
    return """
        ushort4 $sm=ushort4(((const device uchar4 *)$data)[elem]);
        ushort $code=((const device ushort*)$table)[elem];
        ushort4 $nib=(ushort4($code)>>ushort4(0,4,8,12))&ushort(15);
        ushort4 $ex=$nib+ushort($base[0]);
        if(any($nib==ushort(15))) {
            uint r=min($starts[elem>>8],uint($fix_shape[0]-1));
            for (uint c=0;c<4;c++){
                if($nib[c]==15){
                    uint u=elem*4+c;
                    while(r+1 < uint($fix_shape[0]) && $fix[2*r]<u)r++;
                    $ex[c]=ushort($fix[2*r+1]);
                }
            }
        }
        ushort4 $bits=($sm & ushort(127)) | (($sm & ushort(128))<<8) | ($ex<<7);
        float4 $=float4(as_type<bfloat4>($bits));""".replace("$", name)


def one_update(weighted=False):
    return """
       #pragma clang loop unroll(full)
       for(uint b=0;b<GROUP;b++){
          float s=0;
          #pragma clang loop unroll(full)
          for(uint c=0;c<4;c++)s+=q[b][c]*k[c];
          s=simd_sum(s)ADD_BIAS;
          float m=max(maxval[b],s);
          float f=fast::exp(maxval[b]-m);
          float w=fast::exp(s-m);
          z[b]=z[b]*f+w;
          acc[b]=acc[b]*f+w*v;
          maxval[b]=m;
       }
    """.replace("ADD_BIAS", "+importance[head*N+t]" if weighted else "")


@lru_cache(None)
def _kernel(packed, weighted):
    names = ["query", "tk", "tv"]
    if weighted:
        names.append("importance")
    for name, flag in [("k", packed), ("v", packed)]:
        names.extend(
            name + p
            for p in (["data", "table", "fix", "base", "starts"] if flag else ["data"])
        )
    body = """
    uint lane=thread_position_in_grid.x;
    // In a chain, each candidate uses all earlier tokens but no future KV.
    uint slot=thread_position_in_grid.z;
    uint row=thread_position_in_grid.y/(12/GROUP);
    uint head=(thread_position_in_grid.y/(6/GROUP))%2;
    uint first=thread_position_in_grid.y*GROUP;
    uint a=tk_shape[2];
    uint limit=a-query_shape[0]+row+1;
    float4 q[GROUP],acc[GROUP]={};
    float maxval[GROUP],z[GROUP]={};
    #pragma clang loop unroll(full)
    for(uint b=0;b<GROUP;++b){
        maxval[b]=-FLT_MAX;
        q[b]=float4(((const device bfloat4*)query)[(first+b)*32+lane]) * 0.08838834764831845f;
    }
    uint t=slot;
    #pragma clang loop unroll_count(UNR)
    for(;t<N;t+=STRIPES){
      uint elem=(t+head*N)*32+lane;
      READ_HEAD
      UPDATE
    }
    // Keep the MLX strided reduction across the history/tail boundary.
    for(t-=N;t<limit;t+=STRIPES) {
      uint offset=(head*a+t)*32+lane;
      float4 k=float4(((const device bfloat4*)tk)[offset]);
      float4 v=float4(((const device bfloat4*)tv)[offset]);
      UPDATE
    }
    #pragma clang loop unroll(full)
    for(uint b=0;b<GROUP;b++){
        uint index=(first+b)*STRIPES+slot;
        if(lane==0){
            sums[index]=z[b];
            maxima[index]=maxval[b];
        }
        ((device bfloat4*)pieces)[32*index+lane]=bfloat4(acc[b]);
    }
    """
    body = (
        body.replace("UNR", "4")
        .replace("READ_HEAD", load_values("k", packed) + load_values("v", packed))
        .replace("UPDATE", one_update(weighted), 1)
        .replace("UPDATE", one_update())
    )
    return mx.fast.metal_kernel(
        name=f"joint_chains_{int(packed)}_{int(weighted)}",
        input_names=names,
        output_names=["pieces", "sums", "maxima"],
        source=body,
        compile_options={"math_mode": "safe"},
    )


def pair_attention(q, pair, tail):
    """Attend to a validated raw BF16 or resident_kv packed prefix plus a tail."""
    return _attend(q, pair, tail, None)


def weighted_draft(q, pair, tail, bias):
    """Approximate proposal path. Only weight historical rows, never the tail."""
    if bias is None:
        raise ValueError("Expected sampling corrections")
    return _attend(q, pair, tail, bias)


def _attend(q, pair, tail, bias):
    width = q.shape[0]
    if not (
        1 <= width <= 16
        and q.shape == (width, 12, 128)
        and q.dtype == mx.bfloat16
        and len(pair) == len(tail) == 2
        and tail[0].ndim == 4
        and width <= tail[0].shape[2] <= 512
        and all(
            a.shape == (1, 2, tail[0].shape[2], 128) and a.dtype == q.dtype
            for a in tail
        )
    ):
        raise ValueError("Invalid Qwen query or causal tail")
    packed = isinstance(pair[0], (list, tuple))
    args = [q, *tail]
    if packed:
        n = pair[0][0].size // 256
        for data in pair:
            # Shape checks guard the device indices. The reader also checks
            # the SHA-256 of every expanded word during setup.
            if not isinstance(data, (tuple, list)) or len(data) != 5:
                raise ValueError("Invalid packed KV")
            payload, codes, patch, base, starts = data
            if not (
                payload.shape == (2, n * 128)
                and codes.shape == (n * 128,)
                and patch.ndim == 2
                and patch.shape[1] == 2
                and 0 < patch.shape[0] <= n * 256 + 1
                and base.shape == (1,)
                and starts.shape == ((n + 3) // 4,)
                and [a.dtype for a in data]
                == [mx.uint8, mx.uint8, mx.uint32, mx.uint32, mx.uint32]
            ):
                raise ValueError("Invalid packed KV")
            args.extend(data)
    else:
        n = pair[0].size // 256
        if not all(
            isinstance(x, mx.array) and x.shape == (1, 2, n, 128) and x.dtype == q.dtype
            for x in pair
        ):
            raise ValueError("Invalid BF16 KV")
        args.extend(pair)
    if not 4096 <= n <= 2**22:
        raise ValueError("Unsupported prefix length")
    if bias is not None:
        if packed or bias.shape != (1, 2, n) or bias.dtype != mx.float32:
            raise ValueError("Expected one log weight per sampled key and head")
        args.insert(3, bias)
    first = _kernel(packed, bias is not None)
    _, finish = vector_kernels()
    stripes = 64
    group = 3 if width == 1 else 6
    splits = first(
        inputs=args,
        grid=(32, width * 12 // group, stripes),
        threadgroup=(32, 2, 1),
        output_shapes=[
            (width, 12, stripes, 128),
            (width, 12, stripes),
            (width, 12, stripes),
        ],
        output_dtypes=[q.dtype, mx.float32, mx.float32],
        template=[("STRIPES", stripes), ("GROUP", group), ("N", n)],
    )
    return finish(
        inputs=splits,
        grid=(32, 32, width * 12),
        threadgroup=(32, 4, 1),
        output_shapes=[(width, 12, 128)],
        output_dtypes=[q.dtype],
        template=[("STRIPES", stripes)],
    )[0]
