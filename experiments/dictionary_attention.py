"""Evaluate Qwen's first layer directly from a table of distinct input IDs.

Only the first layer has context-independent projected rows before RoPE.
Store each row once per prefill batch shape. Historical positions use their original
rotation. After a complete word-by-word check, the verifier can use the same table
for layer zero and read the other 27 layers from the immutable archive.
"""

from functools import lru_cache

import mlx.core as mx
import numpy as np

from dense_reference import BLOCK
from first_layer import dictionary, projected
from fused_metal import one_update
from grouped_metal import check_backend, vector_kernels

_NAMES = ["token_index", "unrotated", "value_rows", "base"]
_INIT = """
    uint lane=thread_position_in_grid.x;
    uint col=(lane%16)*4;
    float4 freq=exp2(-float4(col,col+1,col+2,col+3)*(base[0]/64.0f));
"""
_LOOKUP = """
    uint offset=(head*unrotated_shape[1]+uint(token_index[t]))*32+lane;
    float4 raw=float4(((const device bfloat4*)unrotated)[offset]);
    // Qwen pairs dimension i with i+64. Fetch the other half from the
    // lane 16 places away. Match rounding of the original rotary kernel.
    float4 mirror=simd_shuffle_xor(raw,16);
    float4 angle=float(t)*freq;
    float4 c=fast::cos(angle);
    float4 s=fast::sin(angle);
    float4 rot=lane<16 ? fma(raw,c,-mirror*s) : fma(mirror,s,raw*c);
    float4 k=float4(bfloat4(rot));
    float4 v=float4(((const device bfloat4*)value_rows)[offset]);
"""


@lru_cache(None)
def _materialize():
    """Reconstruct bounded slices to check every original layer-zero KV bit."""
    return mx.fast.metal_kernel(
        name="audit_first_layer",
        input_names=[*_NAMES, "section"],
        output_names=["keys", "vals"],
        source=_INIT
        + """
            uint row=thread_position_in_grid.y;
            uint t=row+section[0];
            uint head=section[1];
        """
        + _LOOKUP
        + """
            uint index=row*32+lane;
            ((device bfloat4*)keys)[index]=bfloat4(k);
            ((device bfloat4*)vals)[index]=bfloat4(v);
        """,
        compile_options={"math_mode": "safe"},
    )


@lru_cache(None)
def _fused():
    body = (
        _INIT
        + """
      uint slot=thread_position_in_grid.y;
      uint head=thread_position_in_grid.z/(6/GROUP);
      uint first=thread_position_in_grid.z*GROUP;
      uint n=token_index_shape[0];
      uint a=tk_shape[2];
      float4 q[GROUP],acc[GROUP]={};
      float maxval[GROUP],z[GROUP]={};
      #pragma clang loop unroll(full)
      for(uint b=0;b<GROUP;++b){
          maxval[b]=-FLT_MAX;
          q[b]=float4(((const device bfloat4*)query)[(first+b)*32+lane])*0.08838834764831845f;
      }
      uint t=slot;
      #pragma clang loop unroll_count(2)
      for(;t<n;t+=64){
          LOOKUP
          UPDATE
      }
      for(t-=n;t<a;t+=64){
          uint addr=(head*a+t)*32+lane;
          float4 k=float4(((const device bfloat4*)tk)[addr]);
          float4 v=float4(((const device bfloat4*)tv)[addr]);
          UPDATE
      }
      #pragma clang loop unroll(full)
      for(uint b=0;b<GROUP;++b){
          uint index=(first+b)*64+slot;
          if(lane==0){
              sums[index]=z[b];
              maxima[index]=maxval[b];
          }
          ((device bfloat4*)pieces)[32*index+lane]=bfloat4(acc[b]);
      }
    """
    )
    return mx.fast.metal_kernel(
        name="lookup_first_layer",
        input_names=[*_NAMES, "query", "tk", "tv"],
        output_names=["pieces", "sums", "maxima"],
        source=body.replace("LOOKUP", _LOOKUP).replace("UPDATE", one_update()),
        compile_options={"math_mode": "safe"},
    )


class FirstLayerTable:
    def __init__(self, model, ids, *, unpadded=False):
        check_backend()
        if not 4096 <= len(ids) <= 2**21:
            raise ValueError("Unsupported first-layer length")
        tables, indices = dictionary(model, ids, True)
        # A partial final prefill block can use a different BF16 matmul
        # kernel. Reproject it at its original width, retaining one separate
        # row per distinct ID in this block. Never infer exceptions from KV.
        last = len(ids) % BLOCK
        if unpadded and last:
            _, first, inverse = np.unique(
                ids[-last:], return_index=True, return_inverse=True
            )
            indices[-last:] = tables[0].shape[1] + inverse
            rows = mx.array(first, mx.int32)
            tables = tuple(
                mx.concatenate((full, mx.take(edge[0], rows, axis=1)), axis=1)
                for full, edge in zip(
                    tables, projected(model, ids[-last:]), strict=True
                )
            )
        self.data = [
            mx.array(indices, mx.int32),
            *tables,
            mx.array([float(np.log2(1_000_000.0))], mx.float32),
        ]
        mx.eval(self.data)
        self.rows = len(ids)
        self.distinct = tables[0].shape[1]
        if not (
            indices.shape == (len(ids),)
            and indices.min() >= 0
            and indices.max() < self.distinct
            and all(
                x.shape == (2, self.distinct, 128) and x.dtype == mx.bfloat16
                for x in tables
            )
        ):
            raise ValueError("Unexpected Qwen projection table")
        self.nbytes = sum(x.nbytes for x in self.data)
        self.checked = set()

    def check(self, head, original):
        if (
            head not in (0, 1)
            or len(original) != 2
            or any(
                x.shape != (self.rows, 128) or x.dtype != mx.bfloat16 for x in original
            )
        ):
            raise ValueError("Invalid original head")
        self.checked.discard(head)
        for start in range(0, self.rows, 65536):
            count = min(65536, self.rows - start)
            arrays = _materialize()(
                inputs=[*self.data, mx.array([start, head], mx.uint32)],
                grid=(32, count, 1),
                threadgroup=(32, 4 if count % 4 == 0 else 1, 1),
                output_shapes=[(count, 128)] * 2,
                output_dtypes=[mx.bfloat16] * 2,
            )
            matches = mx.stack(
                [
                    mx.all(
                        x.view(mx.uint16) == y[start : start + count].view(mx.uint16)
                    )
                    for x, y in zip(arrays, original, strict=True)
                ]
            )
            if not mx.all(matches).item():
                raise ValueError("First-layer table differs from verified archive")
        self.checked.add(head)

    def attend(self, q, tail):
        if self.checked != {0, 1}:
            raise ValueError("Validate both first-layer heads before drafting")
        return self.proposal(q, tail)

    def proposal(self, q, tail):
        """Score an untrusted suggestion. Never use it to release a token.

        A restored draft sample can propose before its first full verification
        scan. The verified reader and its memoization cache still use attend(),
        which requires bitwise checks against both actual historical heads.
        """
        if not (
            q.shape == (1, 12, 128)
            and q.dtype == mx.bfloat16
            and len(tail) == 2
            and tail[0].ndim == 4
            and 1 <= tail[0].shape[2] <= 512
            and all(
                x.shape == (1, 2, tail[0].shape[2], 128) and x.dtype == q.dtype
                for x in tail
            )
        ):
            raise ValueError("Invalid query or private suffix")
        partial = _fused()(
            inputs=[*self.data, q, *tail],
            grid=(32, 64, 4),
            threadgroup=(32, 1, 1),
            output_shapes=[(1, 12, 64, 128), (1, 12, 64), (1, 12, 64)],
            output_dtypes=[q.dtype, mx.float32, mx.float32],
            template=[("GROUP", 3)],
        )
        return vector_kernels()[1](
            inputs=partial,
            grid=(32, 32, 12),
            threadgroup=(32, 4, 1),
            output_shapes=[(1, 12, 128)],
            output_dtypes=[q.dtype],
            template=[("STRIPES", 64)],
        )[0]


class FirstLayerRound:
    """Use exact first-layer work once, scoped to one tree and one checked table.

    Only the unrotated K and V projections depend solely on the input ID.
    Attention also depends on position and the entire causal suffix. A hit
    therefore requires equality of all BF16 query, key and value bytes.
    No output of a sampled layer enters this cache.
    """

    def __init__(self, table):
        if table.checked != {0, 1}:
            raise ValueError("Check both historical heads before reusing attention")
        self.table = table
        self._saved = {}
        self.hits = 0

    @staticmethod
    def _key(q, tail):
        return tuple(np.asarray(a.view(mx.uint16)).tobytes() for a in (q, *tail))

    def draft(self, q, tail):
        if self._saved is None or len(self._saved) >= 32:
            raise RuntimeError("First-layer proposal round is closed or full")
        out = self.table.attend(q, tail)
        self._saved[self._key(q, tail)] = out
        return out

    def verify(self, q, tails, lengths):
        """Recompute uncached nodes, including leaves the draft never visited."""
        if self._saved is None or self.table.checked != {0, 1}:
            raise RuntimeError("Closed round or invalidated first layer")
        w = len(lengths)
        if not (
            1 <= w <= 32
            and q.shape == (w, 12, 128)
            and q.dtype == mx.bfloat16
            and len(tails) == 2
            and all(
                a.shape == (w, 2, max(lengths), 128) and a.dtype == q.dtype
                for a in tails
            )
            and all(1 <= length <= 512 for length in lengths)
        ):
            raise ValueError("Invalid first-layer query or private KV path")
        saved, self._saved = self._saved, None
        mx.eval(q, tails)
        outputs = []
        for j, length in enumerate(lengths):
            query = q[j : j + 1]
            path = tuple(a[j : j + 1, :, :length] for a in tails)
            y = saved.get(self._key(query, path))
            if y is None:
                y = self.table.attend(query, path)
            else:
                self.hits += 1
            outputs.append(y)
        return mx.concatenate(outputs, axis=0)
