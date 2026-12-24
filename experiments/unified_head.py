"""Read a head straight into reusable MLX storage on Apple Silicon.

One synchronous caller owns the scratch space. Never expose a borrowed K/V
view to callers. A subsequent branch may overwrite it after attention finishes.
"""

import sys

import mlx.core as mx

from dense_archive import HEAD_DIM, HEADS, cache_file
from dense_reference import raw
from native import LAYERS


def read_into(stream, target):
    while target:
        n = stream.readinto(target)
        if not n:
            raise ValueError("Truncated dense KV file")
        target = target[n:]


class UnifiedHead:
    def __init__(self, capacity):
        if capacity <= 0 or sys.byteorder != "little":
            raise ValueError("Expected a positive capacity and little-endian storage")
        self.capacity = capacity
        self.available = 0
        self.arrays = [
            mx.zeros((1, 1, capacity, HEAD_DIM), dtype=mx.uint16) for _ in range(2)
        ]
        mx.eval(self.arrays)
        self.buffers = [memoryview(a).cast("B") for a in self.arrays]
        if any(b.readonly for b in self.buffers):
            raise RuntimeError("This MLX runtime lacks writable unified buffers")

    def load(self, store, layer, head, prefix):
        self.available = 0
        if (
            not 0 < prefix <= min(store.size, self.capacity)
            or not 0 <= layer < LAYERS
            or not 0 <= head < HEADS
        ):
            raise ValueError("Invalid head or prefix")
        n = prefix * HEAD_DIM * 2
        if hasattr(store, "read_pair"):
            store.read_pair(layer, head, self.buffers[0][:n], self.buffers[1][:n])
            self.head = head
            self.available = prefix
            return
        for key, buf in zip(("k", "v"), self.buffers, strict=True):
            if hasattr(store, "read_head_into"):
                store.read_head_into(layer, head, key, buf[:n])
                continue
            with cache_file(store.root, layer, key).open("rb", buffering=0) as stream:
                stream.seek(head * store.size * HEAD_DIM * 2)
                read_into(stream, buf[:n])
            store.bytes_read += n
        self.head = head
        self.available = prefix

    def attend(self, q, scale, prefix, tail):
        if not 0 < prefix <= self.available or len(tail) != 2:
            raise ValueError("Serve branches in descending prefix order")
        return self._apply(q, scale, prefix, tail, commit=False)

    def start(self, head):
        """Begin a fresh prefill with no preceding positions."""
        if head not in range(HEADS):
            raise ValueError("Invalid head")
        self.head = head
        self.available = 0

    def append(self, q, scale, tail):
        """Commit only new prefill rows. Private branches use attend() instead."""
        if len(tail) != 2 or q.shape[2] != tail[0].shape[2]:
            raise ValueError("Expected one KV row per prefill position")
        return self._apply(q, scale, self.available, tail, commit=True)

    def _apply(self, q, scale, prefix, tail, commit):
        length = tail[0].shape[2]
        end = prefix + length
        if (
            end > self.capacity
            or not 0 < q.shape[2] <= length
            or any(
                x.shape != (1, HEADS, length, HEAD_DIM) or x.dtype != mx.bfloat16
                for x in tail
            )
        ):
            raise ValueError("Invalid private KV suffix")
        self.available = prefix
        start = prefix * HEAD_DIM * 2
        for buf, x in zip(self.buffers, tail, strict=True):
            src = raw(x[:, self.head : self.head + 1])
            buf[start : end * HEAD_DIM * 2] = src.tobytes()
        k, v = [a[:, :, :end].view(mx.bfloat16) for a in self.arrays]
        result = mx.fast.scaled_dot_product_attention(
            q,
            k,
            v,
            scale=scale,
            mask="causal" if q.shape[2] > 1 else None,
        )
        # Complete the GPU read before the CPU can install a sibling branch.
        mx.eval(result)
        mx.synchronize()
        if commit:
            self.available = end
        return result
