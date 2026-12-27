"""Overlap disk reads and exact attention using bounded scratch space."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import mlx.core as mx

from dense_archive import HEAD_DIM, HEADS
from dense_reference import raw
from native import LAYERS
from packed_archive import HEAD_ROW
from unified_head import UnifiedHead


@lru_cache(None)
def _prompt_stream():
    # Reuse one queue per calling thread instead of allocating a stream
    # for every prompt. All model work stays on the calling thread.
    return mx.new_thread_local_stream(mx.gpu)


class PrefetchHead:
    """Consume every head once in layer order, with at most one read ahead.

    The main thread owns all MLX operations. The coordinator thread only asks
    the archive to fill a disjoint, already allocated set of byte buffers. It
    must use a separate executor from any file workers used inside the archive.
    """

    def __init__(self, capacity, *, keys_only=False, layers=LAYERS, overlap=False):
        if not 1 <= layers <= LAYERS:
            raise ValueError("Invalid number of layers")
        self.layers = layers
        self.side = _prompt_stream() if overlap else None
        self.reading = None
        self.live = UnifiedHead(capacity)
        self.keys_only = keys_only
        if keys_only:
            # At 4M positions a single extra K array is about 1.07 GB. The
            # previous V buffer can be reused after the live attention finishes.
            self.keys = mx.zeros_like(self.live.arrays[0])
            mx.eval(self.keys)
            self.buf = memoryview(self.keys).cast("B")
            if self.buf.readonly:
                raise RuntimeError("Expected writable unified buffers")
        else:
            self.spare = UnifiedHead(capacity)
        self.pending = None
        self.worker = None
        self.active = False

    def __enter__(self):
        if self.worker is not None:
            raise RuntimeError("Each prefetch workspace is single use")
        self.worker = ThreadPoolExecutor(1)
        self.active = True
        return self

    def _finish_attention(self):
        if self.reading is not None:
            mx.synchronize(self.side)
            self.reading = None

    def __exit__(self, kind, error, trace):
        try:
            self._finish_attention()
        finally:
            self.worker.shutdown(wait=True)
            self.active = False
        if self.pending and kind is None:
            self.pending[-1].result()
            raise RuntimeError("Incomplete layer traversal")

    def load(self, store, layer, head, prefix):
        if not self.active:
            raise RuntimeError("Use prefetch inside its context")
        # CPU file workers can reuse a head as soon as we rotate the buffers.
        self._finish_attention()
        if self.pending is None:
            if (layer, head) != (0, 0):
                raise ValueError("Start from the first KV head")
            self.live.load(store, layer, head, prefix)
        else:
            archive, index, size, task = self.pending
            task.result()
            if store is not archive or (layer, head) != index or prefix != size:
                raise ValueError("Mismatched archive, read order or prefix")
            self.pending = None
            if self.keys_only:
                self.live.available = 0
                self.live.arrays[0], self.keys = self.keys, self.live.arrays[0]
                self.live.buffers[0], self.buf = self.buf, self.live.buffers[0]
                values = self.live.buffers[1][: prefix * HEAD_ROW]
                store.read_head_into(layer, head, "v", values)
                self.live.head = head
                self.live.available = prefix
            else:
                self.live, self.spare = self.spare, self.live
        next_layer, next_head = divmod(layer * 2 + head + 1, 2)
        if next_layer < self.layers:
            if self.keys_only:
                task = self.worker.submit(
                    store.read_head_into,
                    next_layer,
                    next_head,
                    "k",
                    self.buf[: prefix * HEAD_ROW],
                )
            else:
                task = self.worker.submit(
                    self.spare.load, store, next_layer, next_head, prefix
                )
            self.pending = store, (next_layer, next_head), prefix, task

    def attend(self, q, scale, prefix, tail):
        if not self.active:
            raise RuntimeError("Use prefetch inside its context")
        if self.side is None:
            return self.live.attend(q, scale, prefix, tail)
        # A second suffix also overwrites this head, even without a load.
        self._finish_attention()
        # UnifiedHead.attend synchronizes before returning. Keep the
        # fingerprinted prefill implementation unchanged and queue this
        # reader's private suffix directly in the inactive end of the buffer.
        active = self.live
        if not 0 < prefix <= active.available or len(tail) != 2 or tail[0].ndim != 4:
            raise ValueError("Invalid prefix or suffix pair")
        length = tail[0].shape[2]
        end = prefix + length
        if (
            end > active.capacity
            or not 0 < q.shape[2] <= length
            or any(
                x.shape != (1, HEADS, length, HEAD_DIM) or x.dtype != mx.bfloat16
                for x in tail
            )
        ):
            raise ValueError("Invalid private KV suffix")
        active.available = prefix
        with mx.stream(self.side):
            for buf, x in zip(active.buffers, tail, strict=True):
                words = raw(x[:, active.head : active.head + 1])
                buf[prefix * HEAD_ROW : end * HEAD_ROW] = words.tobytes()
            k, v = (a[:, :, :end].view(mx.bfloat16) for a in active.arrays)
            self.reading = active.attention(q, k, v, scale)
            mx.async_eval(self.reading)
        return self.reading
