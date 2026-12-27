"""Process a bounded suffix one layer at a time with the original Qwen4 decoder."""

import math
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from .history import append, packed, path_for, restore_kv
from .weights import lang, raw


def array_from_file(file, shape):
    a = np.fromfile(file, "<u2", count=math.prod(shape)).reshape(shape)
    return mx.array(a).view(mx.bfloat16)


class PrefillCache(lang.QSAKVCache):
    """Own one contiguous layer and append only after the preceding evaluation.

    The sparse prefill kernel uses the physical K/V length as a stride. Native
    selected blocks and per-query causal ends bound every access to valid rows.
    """

    def __init__(self, root, i, start, end):
        super().__init__()
        self.keys = mx.zeros((1, 2, end, 256), mx.bfloat16)
        self.values = mx.zeros((1, 2, end, 256), mx.bfloat16)
        self.index_keys = mx.zeros((1, end, 128), mx.bfloat16)
        self.index_position_ids = mx.arange(end, dtype=mx.int32)[None]
        mx.eval(self.keys, self.values, self.index_keys, self.index_position_ids)
        if start:
            restore_kv(root, i, raw(self.keys), raw(self.values), start)
            with path_for(root, i, "index").open("rb") as f:
                view = memoryview(raw(self.index_keys)[:, :start]).cast("B")
                if f.readinto(view) != view.nbytes:
                    raise ValueError("Missing indexer keys")
            self.index_block_keys = array_from_file(
                path_for(root, i, "pool"), (1, 1, start // 4, 128)
            )
            self.index_block_ratio = 4
        self.offset = start

    def update_and_fetch(self, keys, values):
        a = self.offset
        b = a + keys.shape[2]
        if (
            b > self.keys.shape[2]
            or b - a < 2
            or keys.dtype != mx.bfloat16
            or values.dtype != mx.bfloat16
        ):
            raise ValueError("Expected contiguous BF16 prefill")
        mx.eval(keys, values)
        raw(self.keys)[:, :, a:b] = raw(keys)
        raw(self.values)[:, :, a:b] = raw(values)
        self.offset = b
        return self.keys, self.values

    def update_indexer(self, keys, position_ids):
        a = self.offset
        b = a + keys.shape[1]
        if keys.dtype != mx.bfloat16 or b > self.index_keys.shape[1]:
            raise ValueError("Unexpected QSA projection")
        raw(self.index_keys)[:, a:b] = raw(keys)
        return self.index_keys[:, :b], self.index_position_ids[:, :b]

    def persist(self, root, i, start, end):
        if self.offset != end or self.index_block_keys.shape[2] * 4 != end:
            raise ValueError("Incomplete QSA prefill")
        k, v = raw(self.keys), raw(self.values)
        pieces = (
            packed(k[:, :, a : min(a + 8192, end)], v[:, :, a : min(a + 8192, end)])
            for a in range(start, end, 8192)
        )
        return {
            "kv": append(root, i, "kv", start, end, pieces),
            "index": append(
                root, i, "index", start, end, [raw(self.index_keys)[:, start:end]]
            ),
            "pool": append(
                root,
                i,
                "pool",
                start,
                end,
                [raw(self.index_block_keys)[:, :, start // 4 : end // 4]],
            ),
        }


def tile_selector(indexer, width, grouped=False):
    """Bound the FP32 score matrix without changing the visible block set.

    Every tile sees the same full width and the same causal ends as the
    original invocation. Use the installed indexer for normalization, rotary
    positions, pooling, FP32 scoring, masking and the top-k partition.
    """
    select = indexer.select_from_projected

    def tiled(qk, cache, position_ids):
        batch, n, _ = qk.shape
        if grouped and cache.offset >= 4096:
            from .selection import text_select

            return text_select(indexer, qk, cache, position_ids, width)
        if n <= width:
            return select(qk, cache, position_ids)
        if batch != 1 or n % 4 or width < 2 or width % 4:
            raise ValueError("Unaligned prefill tile")
        if position_ids is None:
            position_ids = indexer._default_position_ids(1, cache.offset, n)
        projected = qk.reshape(batch, n, indexer.n_heads + 1, indexer.head_dim)
        complete = cache.update_indexer(projected[:, :, -1], position_ids)
        proxy = SimpleNamespace(
            offset=cache.offset,
            update_indexer=lambda *_: complete,
            index_block_keys=cache.index_block_keys,
            index_block_ratio=cache.index_block_ratio,
        )
        blocks = []
        for a in range(0, n, width):
            proxy.index_offset = cache.offset + a
            result = select(
                qk[:, a : a + width], proxy, position_ids[..., a : a + width]
            )
            mx.eval(result.selected_blocks, proxy.index_block_keys)
            blocks.append(result.selected_blocks)
        cache.index_block_keys = proxy.index_block_keys
        cache.index_block_ratio = proxy.index_block_ratio
        ends = mx.arange(cache.offset + 1, cache.offset + n + 1, dtype=mx.int32)[None]
        return SimpleNamespace(
            selected_blocks=mx.concatenate(blocks, axis=1),
            query_ends=ends,
            complete_counts=ends // 4,
            left_padding=result.left_padding,
            key_len=result.key_len,
            zero_padding=True,
        )

    indexer.select_from_projected = tiled
    return select
