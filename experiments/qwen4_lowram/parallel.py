"""Read the model's chosen rows straight into reusable MLX buffers.

Single outstanding request only. Synchronizing the next layer's selected IDs
also completes all consumers of the previous layer's panel. A completed step
waits for its output logits before the next question or generated token.
"""

import fcntl
import os

import mlx.core as mx
import numpy as np

from .experts import SelectedExperts
from .gather import HotBlocks, Panel, Tables, kv_blocks, library
from .slots import ExpertSlots
from .weights import TYPES, Store, raw


def random_access(fd):
    # Darwin F_RDAHEAD. Do this only on descriptors owned by this reader.
    fcntl.fcntl(fd, getattr(fcntl, "F_RDAHEAD", 45), 0)
    return fd


class Embeddings:
    """Gather a few quantized token rows, then use the original dequantizer."""

    def __init__(self, store):
        self.store = store
        self.name = "language_model.model.embed_tokens"
        self.params = store.q[self.name]
        if store.c.tie_word_embeddings:
            raise ValueError("Requires a separate output head")

    def __call__(self, tokens):
        ids = np.asarray(tokens).reshape(-1).tolist()
        parts = []
        for field in ("weight", "scales", "biases"):
            file, start, size, shape, dtype = self.store.data[self.name + "." + field]
            fd = self.store.files[file].fileno()
            width = size // shape[0]
            rows = np.empty((len(ids), *shape[1:]), dtype=TYPES[dtype])
            for j, token in enumerate(ids):
                if not 0 <= token < shape[0]:
                    raise ValueError("Bad vocabulary index")
                if os.preadv(fd, [rows[j]], start + token * width) != width:
                    raise OSError("Incomplete input embedding")
            self.store.embedding_bytes += rows.nbytes
            value = mx.array(rows).reshape(*tokens.shape, *shape[1:])
            parts.append(value.view(mx.bfloat16) if dtype == "BF16" else value)
        return mx.dequantize(*parts, **self.params)


class ParallelStore(Store):
    def __init__(self, model, root, *, workers=4, expert_slots=0):
        if not 1 <= workers <= 16:
            raise ValueError("Worker count must be between 1 and 16")
        if expert_slots and not 8 <= expert_slots <= 256:
            raise ValueError("Use 0 or 8 to 256 expert slots")
        self.expert_slots = expert_slots
        self.warm_prompts = False
        self.reused_bytes = 0
        library()
        super().__init__(model, root)
        self.workers = workers
        self.embedding_bytes = 0
        self.tensors = {}
        self.blocks = {}
        self.kv_slots = 0
        self.hot = {}
        self.descriptors = {}
        for f in self.files.values():
            random_access(f.fileno())

    def embed(self):
        return Embeddings(self)

    @property
    def hot_bytes(self):
        return sum(cache.hits for cache in self.hot.values()) * 8192

    def close(self):
        self.hot.clear()
        for fd in self.descriptors.values():
            os.close(fd)
        self.descriptors.clear()
        super().close()

    def _fd(self, path):
        if path not in self.descriptors:
            self.descriptors[path] = os.open(path, os.O_RDONLY)
            random_access(self.descriptors[path])
        return self.descriptors[path]

    def prompt(self, path, prefix, historical, k, v):
        start = len(historical) * 4
        buf = mx.zeros((2, 1, 2, start + k.shape[2], 256), dtype=mx.bfloat16)
        mx.eval(buf)
        view = raw(buf)
        kv_blocks(
            self._fd(path), prefix, historical, view, workers=min(16, 2 * self.workers)
        )
        view[0, :, :, start:] = raw(k)
        view[1, :, :, start:] = raw(v)
        return buf

    def singleton(self, path, prefix, historical, k, v, ordered, positions, length):
        # Single and paired attention each use one panel. Reading the next
        # layer's selected blocks synchronizes the previous consumer.
        blocks = self.blocks
        if length not in blocks:
            # Keep a single layout. An unusually skewed selection can require
            # more lanes than a usual 4K panel and must not accumulate.
            blocks.clear()
            buf = mx.zeros((2, 1, 2, length, 256), dtype=mx.bfloat16)
            mx.eval(buf)
            blocks[length] = (buf, raw(buf))
        buf, view = blocks[length]
        n = 4 * len(historical)
        fd = self._fd(path)
        if self.kv_slots and fd not in self.hot:
            self.hot[fd] = HotBlocks(fd, self.kv_slots)
        kv_blocks(
            fd,
            prefix,
            historical,
            view,
            positions[:n:4] // 4,
            workers=min(16, 2 * self.workers),
            hot=self.hot.get(fd),
        )
        if n < len(positions):
            dest = positions[n:]
            suffix = ordered[len(historical) :] - prefix
            rows = (suffix[:, None] * 4 + np.arange(4)).reshape(-1)[: len(dest)]
            view[0, :, :, dest] = raw(k)[:, :, rows].transpose(2, 0, 1, 3)
            view[1, :, :, dest] = raw(v)[:, :, rows].transpose(2, 0, 1, 3)
        return buf


def allocate(shapes, count):
    arrays = [
        mx.zeros((count, *shape), dtype=mx.bfloat16 if dtype == "BF16" else mx.uint32)
        for shape, dtype in shapes
    ]
    mx.eval(arrays)
    return arrays, Panel([raw(x) for x in arrays])


class ParallelExperts(SelectedExperts):
    def __init__(self, st, base, switch):
        super().__init__(st, base, switch)
        self.shards = Tables(self.maps)
        self.slots = ExpertSlots(st.expert_slots) if st.expert_slots else None
        self.panel = None

    def _fill(self, ids, dest):
        self.st.read += self.shards.read(self.panel[1], ids, dest, self.st.workers)

    def _switch(self, values, x, local, *args, **kwargs):
        try:
            for data, (module, field, *_) in zip(values, self.maps, strict=True):
                module[field] = data
            return self.switch(x, local, *args, **kwargs)
        finally:
            for module, field, *_ in self.maps:
                module[field] = None

    def _cached(self, x, indices, ids, inverse, *args, **kwargs):
        if self.panel is None:
            self.panel = allocate(self.shards.shapes, self.slots.capacity)
        values, panel = self.panel
        before = self.st.read
        positions = self.slots.lookup(ids, self._fill)
        self.st.reused_bytes += len(ids) * panel.row_size - (self.st.read - before)
        if inverse is not None:
            positions = np.array(positions, dtype=np.uint32)[inverse]
        local = mx.array(positions, dtype=indices.dtype).reshape(indices.shape)
        return self._switch(values, x, local, *args, **kwargs)

    def _prompt(self, panel, ids, actual):
        # A long prompt can exceed the permanent cache capacity. The shared
        # scratch panel is big enough. Fill only missing rows from the shards.
        workers = self.st.workers
        cache = self.slots.resident
        cold, source, target = [], [], []
        for j, key in enumerate(ids.tolist()):
            if key in cache:
                source.append(cache[key])
                target.append(j)
            else:
                cold.append(j)
        if cold:
            self.st.read += self.shards.read(panel, ids[cold], cold, workers)
        if source:
            panel.copy_from(self.panel[1], source, target, workers)
            self.st.reused_bytes += len(source) * panel.row_size
        free = self.slots.capacity - len(cache)
        if not free:
            return
        if self.panel is None:
            self.panel = allocate(self.shards.shapes, self.slots.capacity)
        # On the first prompt, save its most frequent rows in empty slots.
        # No look-ahead and no extra file reads. The decoder can evict them.
        missing = ids[cold]
        freq = np.bincount(actual.ravel(), minlength=256)
        seed = missing[np.argsort(-freq[missing], kind="stable")[:free]]

        def fill(keys, dest):
            rows = np.searchsorted(ids, keys)
            self.panel[1].copy_from(panel, rows, dest, workers)

        self.slots.lookup(seed.tolist(), fill)

    def __call__(self, x, indices, *args, **kwargs):
        # Materializing the current routes completes the previous use of the
        # panel. Never overwrite an input of a pending Metal operation.
        actual = np.asarray(indices)
        self.requests += 1
        if self.slots and actual.size == 8:
            self.count += 8
            return self._cached(
                x, indices, actual.reshape(-1).tolist(), None, *args, **kwargs
            )
        ids, inverse = np.unique(actual, return_inverse=True)
        self.count += len(ids)
        if self.slots and len(ids) <= self.slots.capacity:
            return self._cached(x, indices, ids.tolist(), inverse, *args, **kwargs)
        # This checkpoint selects eight experts per token. A multi-token
        # question can use any subset of the 256. Grow the scratch area
        # geometrically and drop the old one when a larger question arrives.
        key = "decode" if len(ids) <= 8 else "prompt"
        item = self.st.tensors.get(key)
        if item is None or len(ids) > item[1].capacity:
            capacity = max(8, 1 << (len(ids) - 1).bit_length())
            self.st.tensors[key] = allocate(self.shards.shapes, capacity)
        values, panel = self.st.tensors[key]
        if self.slots and self.st.warm_prompts:
            self._prompt(panel, ids, actual)
        else:
            self.st.read += self.shards.read(panel, ids, workers=self.st.workers)
        local = mx.array(inverse.reshape(indices.shape), dtype=indices.dtype)
        if len(ids) < panel.capacity:
            values = [data[: len(ids)] for data in values]
        return self._switch(values, x, local, *args, **kwargs)
