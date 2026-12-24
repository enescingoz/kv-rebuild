"""Share one disk-backed KV head at a time across branches.

A Qwen2.5-1.5B KV head serves six query heads. Keep Q/K/V projection
shapes identical to stock. Only the independent SDPA groups are separated.
"""

from pathlib import Path

import mlx.core as mx
import numpy as np

from dense_archive import HEAD_DIM, HEADS, cache_file
from dense_reference import measure, raw
from native import LAYERS
from staged_dense import decoder

GROUP = 6


def group_attention(q, k, v, scale):
    """Preserve stock MLX reduction geometry while storing only one Qwen KV head.

    At widths 6-8, six queries per head cross the 32-row threshold for
    MLX 0.32.5 split attention. Its partition count depends on the number
    of KV heads. Broadcast this head twice as a view and duplicate only
    the small query. No output from the second group is needed.
    """
    width = q.shape[2]
    mask = "causal" if width > 1 else None
    if 6 <= width <= 8 and k.shape[2] >= 128:
        if q.shape[1] != GROUP or k.shape[1] != 1 or k.shape != v.shape:
            raise ValueError("Expected one Qwen KV head and six query heads")
        shape = (k.shape[0], HEADS, *k.shape[2:])
        k = mx.broadcast_to(k, shape)
        v = mx.broadcast_to(v, shape)
        q = mx.concatenate([q, q], axis=1)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)[
            :, :GROUP
        ]
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


def read_prefix(path: Path, size, head, prefix, space):
    """Read one contiguous prefix, reserving space for branch-local KV."""
    if not 0 <= head < HEADS or not 0 < prefix <= space <= size:
        raise ValueError("Invalid head range")
    array = np.empty((1, 1, space, HEAD_DIM), dtype="<u2")
    with path.open("rb", buffering=0) as f:
        f.seek(head * size * HEAD_DIM * 2)
        buf = memoryview(array[0, 0, :prefix]).cast("B")
        while buf:
            got = f.readinto(buf)
            if not got:
                raise ValueError("Truncated head")
            buf = buf[got:]
    return array


class Head:
    """Private scratch for one KV head. Serve longest prefixes first.

    Shorter branches may overwrite positions after their prefix. Subsequently
    reading a longer prefix would expose a sibling's KV and is forbidden.
    """

    def __init__(self, store, layer, head, prefix, space):
        self.head = head
        self.available = prefix
        self.buffers = [
            read_prefix(
                cache_file(store.root, layer, key), store.size, head, prefix, space
            )
            for key in ("k", "v")
        ]
        store.bytes_read += 2 * prefix * HEAD_DIM * 2

    def branch(self, prefix, tail):
        if not 0 < prefix <= self.available:
            raise ValueError("Load branches in descending prefix order")
        stop = prefix + tail[0].shape[2]
        if (
            stop > self.buffers[0].shape[2]
            or stop <= prefix
            or tail[0].shape != tail[1].shape
        ):
            raise ValueError("Invalid suffix")
        self.available = prefix
        tensors = []
        for buf, tensor in zip(self.buffers, tail, strict=True):
            buf[:, :, prefix:stop] = raw(tensor[:, self.head : self.head + 1])
            x = mx.array(buf[:, :, :stop]).view(mx.bfloat16)
            mx.eval(x)
            tensors.append(x)
        return tensors


def project(block, h, cache):
    """Retain only a branch's new K/V between decode steps."""
    z = block.input_layernorm(h)
    a = block.self_attn
    n = z.shape[1]

    def heads(layer, count):
        return layer(z).reshape(1, n, count, HEAD_DIM).transpose(0, 2, 1, 3)

    q = a.rope(heads(a.q_proj, GROUP * HEADS), offset=cache.offset)
    k = a.rope(heads(a.k_proj, HEADS), offset=cache.offset)
    v = heads(a.v_proj, HEADS)
    tail = (k, v)
    if cache.tail is not None:
        tail = tuple(
            mx.concatenate([p, t], axis=2)
            for p, t in zip(cache.tail, tail, strict=True)
        )
    cache.tail = tail
    cache.offset += n
    mx.eval(q, tail)
    return q


def split_step(path, output, slab, caches, inputs, *, scratch=None, layers=None):
    h = hidden_step(
        path, output, slab, caches, inputs, LAYERS, scratch=scratch, layers=layers
    )
    return [measure(output, output.norm(x)) for x in h]


def hidden_step(
    path, output, slab, caches, inputs, depth, *, scratch=None, layers=None
):
    """Return unnormalized hidden states. A partial depth never produces logits."""
    if not 0 < depth <= LAYERS:
        raise ValueError("Invalid decoder depth")
    h = [output.embed_tokens(mx.array(x, dtype=mx.int32)[None]) for x in inputs]
    order = sorted(range(len(caches)), key=lambda j: -caches[j][0].prefix)
    for i in range(depth):
        block = decoder(path, i) if layers is None else layers[i]
        a = block.self_attn
        queries = [project(block, x, c[i]) for x, c in zip(h, caches, strict=True)]
        outputs = [[] for _ in h]
        for head in range(HEADS):
            if scratch is None:
                view = Head(
                    slab.archive, i, head, slab.end, max(c[i].offset for c in caches)
                )
            else:
                scratch.load(slab.archive, i, head, slab.end)
            for j in order:
                c = caches[j][i]
                q = queries[j][:, head * GROUP : (head + 1) * GROUP]
                if scratch is not None:
                    outputs[j].append(scratch.attend(q, a.scale, c.prefix, c.tail))
                    continue
                keys, values = view.branch(c.prefix, c.tail)
                result = group_attention(q, keys, values, a.scale)
                mx.eval(result)
                outputs[j].append(result)
                del keys, values, result
            if scratch is None:
                del view
        for j, pieces in enumerate(outputs):
            joined = (
                mx.concatenate(pieces, axis=1).transpose(0, 2, 1, 3).reshape(h[j].shape)
            )
            h[j] = h[j] + a.o_proj(joined)
            h[j] = h[j] + block.mlp(block.post_attention_layernorm(h[j]))
            mx.eval(h[j])
        del block, a
    return h
