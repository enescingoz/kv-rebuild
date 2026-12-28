"""Read Qwen4's native block selection, preserving the active kernel's order."""

import os
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import numpy as np

from .build import get_recurrent, recurrent
from .gather import joint_layout
from .history import BLOCK_BYTES, KV_SHAPE, LAYERS, path_for, read_report, unpack
from .pack import compact_mask
from .prefill import array_from_file
from .weights import lang, raw


class Tail:
    """Completed blocks are already pooled. Only suffix keys may be sliced."""

    def __init__(self, base, tail):
        self.base = base
        self.tail = tail
        self.shape = (1, base + tail.shape[1], 128)
        self.dtype = tail.dtype

    def __getitem__(self, pair):
        batch, rows = pair
        if rows.start < self.base or rows.stop > self.shape[1] or rows.step is not None:
            raise ValueError("Unexpected access to pooled index history")
        return self.tail[batch, rows.start - self.base : rows.stop - self.base]


class History:
    def __init__(self, root, n, *, io=None):
        self.io = io
        if not 4096 <= n <= 1_000_000 or n % 4:
            raise ValueError("Expected an aligned prefix of at least 4096 positions")
        self.root = Path(root)
        self.n = n
        self.report = read_report(root, n)
        self.recurrent = get_recurrent(root, n)
        self.maps = {}
        self.pool = {}
        for i in LAYERS:
            self.maps[i] = path_for(root, i, "kv")
            if self.maps[i].stat().st_size < n // 4 * BLOCK_BYTES:
                raise OSError("Missing QSA blocks")
            self.pool[i] = array_from_file(
                path_for(root, i, "pool"), (1, 1, n // 4, 128)
            )
        mx.eval(self.recurrent, self.pool)

    def new(self, compact=True):
        if compact and (
            mx.device_info()["architecture"] != "applegpu_g17g"
            or os.environ.get("MLX_SDPA_BLOCKS", "0") not in ["0", "64"]
        ):
            raise ValueError(
                "Compact singleton packing was validated only for the M5 64-lane kernel"
            )
        return [
            SelectedCache(self, i, compact)
            if i in LAYERS
            else recurrent(i, self.recurrent)
            for i in range(40)
        ]


def attend_panel(q, buf, scale, mask):
    """Reuse one historical panel while retaining the short-query SDPA reduction."""

    def part(query, visible):
        return mx.fast.scaled_dot_product_attention(
            query, buf[0], buf[1], scale=scale, mask=visible[None, None]
        )

    if q.shape[2] <= 4:
        return part(q, mask)
    # Longer calls changed BF16 results on M5. Bound the number of queries,
    # leaving the positions and reduction order within each query untouched.
    return mx.concatenate(
        [part(q[:, :, :4], mask[:4]), part(q[:, :, 4:], mask[4:])], axis=2
    )


class SelectedCache(lang.QSAKVCache):
    def __init__(self, source, layer, compact):
        super().__init__()
        self.base = source.n
        self.offset = source.n
        self.history = source
        self.layer = layer
        self.source = source.maps[layer]
        self.index_block_keys = source.pool[layer]
        self.index_block_ratio = 4
        self.compact = compact
        self.bytes = 0
        self.union_bytes = 0
        self.calls = 0
        self.max_span = 0

    def update_indexer(self, keys, position_ids):
        if self.index_keys is None:
            self.index_keys = keys
        else:
            self.index_keys = mx.concatenate([self.index_keys, keys], axis=1)
        end = self.offset + keys.shape[1]
        return Tail(self.base, self.index_keys), mx.arange(end, dtype=mx.int32)[None]

    def update_and_fetch(self, keys, values):
        if self.keys is None:
            self.keys, self.values = keys, values
        else:
            self.keys = mx.concatenate([self.keys, keys], axis=2)
            self.values = mx.concatenate([self.values, values], axis=2)
        self.offset += keys.shape[2]
        return self.keys, self.values

    def _rows(self, historical, k, v):
        prefix = self.base // 4
        # Copy just the selected pages. Release each layer mapping promptly.
        source = np.memmap(
            self.source, mode="r", dtype="<u2", shape=(prefix, *KV_SHAPE)
        )
        blocks = source[historical]
        del source
        if blocks.nbytes != len(historical) * BLOCK_BYTES:
            raise OSError("Incomplete block fetch")
        count = len(historical) * 4
        suffix = k.shape[2]
        data = np.empty((2, 1, 2, count + suffix, 256), dtype="<u2")
        unpack(blocks, data[0, :, :, :count], data[1, :, :, :count])
        data[0, :, :, count:] = raw(k)
        data[1, :, :, count:] = raw(v)
        return data

    def attend_joint(self, q, k, v, selected, scale, traffic):
        """Read a shared historical block once for the entire verification pass."""
        rows = len(traffic)
        if (
            rows not in range(2, 9)
            or q.shape != (1, 16, rows, 256)
            or selected.shape != (1, rows, 512)
            or not self.compact
            or self.history.io is None
        ):
            raise ValueError("Unexpected joint QSA configuration")
        mx.eval(selected, k, v)
        ids = raw(selected)[0]
        order, positions, mask = joint_layout(ids, self.offset)
        prefix = self.base // 4
        self.history.pool[self.layer] = self.index_block_keys[:, :, :prefix]
        historical = order[order < prefix]
        buf = self.history.io.singleton(
            self.source, prefix, historical, k, v, order, positions, mask.shape[1]
        )
        for j in range(rows):
            demand = int(np.count_nonzero(ids[j] < prefix)) * BLOCK_BYTES
            traffic[j] += demand
            self.bytes += demand
        self.union_bytes += len(historical) * BLOCK_BYTES
        self.calls += rows
        self.max_span = max(self.max_span, mask.shape[1])
        return attend_panel(q, buf, scale, mx.array(mask))

    def attend(self, native, q, k, v, selected, ends, options):
        if not options["causal"] or options["block_size"] != 4 or q.shape[0] != 1:
            raise ValueError("Only unpadded causal text input is supported")
        mx.eval(k, v, selected)
        numbers = raw(selected)
        prefix = self.base // 4
        if numbers.min() < 0 or numbers.max() >= self.offset // 4:
            raise ValueError("Unexpected QSA block selection")
        historical = np.unique(numbers[numbers < prefix])
        count = len(historical) * 4
        self.bytes += len(historical) * BLOCK_BYTES
        self.calls += 1
        shift = self.base - count
        direct = self.history.io
        if direct is not None:
            # Reuse only the immutable prefix from the evaluated concatenation.
            # This avoids holding two complete indices for the next question.
            self.history.pool[self.layer] = self.index_block_keys[:, :, :prefix]
        if q.shape[2] > 1:
            mapped = np.where(
                numbers < prefix,
                np.searchsorted(historical, numbers),
                numbers - shift // 4,
            )
            local = (
                mx.array(self._rows(historical, k, v)).view(mx.bfloat16)
                if direct is None
                else direct.prompt(self.source, prefix, historical, k, v)
            )
            self.max_span = max(self.max_span, local.shape[3])
            return native(
                q,
                local[0],
                local[1],
                mx.array(mapped, dtype=mx.int32),
                ends - shift,
                **options,
            )
        # This checkpoint uses masked two-pass vector SDPA on a singleton.
        # Relocate selected tokens without changing their partial or their
        # chronological rank within it. Keep the original mask for the tail.
        if options.get("allow_sparse_decode") or options["mask"] is not None:
            raise ValueError("Unexpected singleton kernel")
        ordered = np.sort(numbers.reshape(-1))
        if self.offset % 4:
            ordered = np.append(ordered, self.offset // 4)
        positions, mask = compact_mask(ordered, self.offset, compact=self.compact)
        if direct is not None:
            buf = direct.singleton(
                self.source,
                prefix,
                historical,
                k,
                v,
                ordered,
                positions,
                len(mask),
            )
        else:
            data = self._rows(historical, k, v)
            rel = np.where(
                ordered < prefix,
                np.searchsorted(historical, ordered),
                ordered - shift // 4,
            )
            rows = (rel[:, None] * 4 + np.arange(4)).reshape(-1)[: len(positions)]
            buf = mx.zeros((2, 1, 2, len(mask), 256), dtype=mx.bfloat16)
            mx.eval(buf)
            raw(buf)[:, :, :, positions] = data[:, :, :, rows]
        self.max_span = max(self.max_span, len(mask))
        return mx.fast.scaled_dot_product_attention(
            q,
            buf[0],
            buf[1],
            scale=options["scale"],
            mask=mx.array(mask)[None, None, None],
        )


@contextmanager
def selected_attention():
    """Redirect only the experiment's selected caches in this single-process CLI."""
    native = lang.dispatch_qsa_attention

    def dispatch(q, k, v, blocks, ends, **kwargs):
        cache = kwargs["cache"]
        if isinstance(cache, SelectedCache):
            return cache.attend(native, q, k, v, blocks, ends, kwargs)
        return native(q, k, v, blocks, ends, **kwargs)

    lang.dispatch_qsa_attention = dispatch
    try:
        yield
    finally:
        lang.dispatch_qsa_attention = native
