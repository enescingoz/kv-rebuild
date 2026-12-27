"""Fetch the exact quantized rows requested by the unmodified MoE router."""

import os

import mlx.core as mx
import numpy as np

from .weights import raw


class SelectedExperts:
    """For short prompts, keep the native SwitchGLU with a compact expert axis."""

    def __init__(self, st, base, switch):
        self.switch = switch
        self.count = 0
        self.requests = 0
        self.st = st
        self.maps = []
        for part in ("gate_proj", "up_proj", "down_proj"):
            linear = getattr(switch, part)
            for name in ("weight", "scales", "biases"):
                key = f"{base}.{part}.{name}"
                file, offset, _, shape, dtype = st.data[key]
                f = st.files[file].fileno()
                self.maps.append((linear, name, f, offset, tuple(shape[1:]), dtype))
                linear[name] = None

    def __call__(self, x, indices, *args, **kwargs):
        ids, inverse = np.unique(np.asarray(indices), return_inverse=True)
        self.count += len(ids)
        self.requests += 1
        # Use file offsets instead of retaining every visited mmap page in RSS.
        # All buffers are newly allocated, synchronized before filling, and
        # immutable once handed to the native expert kernels.
        dest = [
            mx.zeros(
                (len(ids), *shape), dtype=mx.bfloat16 if dtype == "BF16" else mx.uint32
            )
            for _, _, _, _, shape, dtype in self.maps
        ]
        mx.eval(dest)
        row_ids = ids.tolist()
        for values, (module, name, fd, offset, _, _) in zip(
            dest, self.maps, strict=True
        ):
            buf = memoryview(raw(values)).cast("B")
            width = buf.nbytes // len(ids)
            for j, expert in enumerate(row_ids):
                if (
                    os.preadv(
                        fd, [buf[j * width : (j + 1) * width]], offset + expert * width
                    )
                    != width
                ):
                    raise OSError("Incomplete expert row")
            self.st.read += buf.nbytes
            module[name] = values
        local = mx.array(inverse.reshape(indices.shape), dtype=indices.dtype)
        try:
            return self.switch(x, local, *args, **kwargs)
        finally:
            for module, name, *_ in self.maps:
                module[name] = None
