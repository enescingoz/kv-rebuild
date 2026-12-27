"""Verify a full candidate tree in small losslessly decoded disk segments."""

import gc
from collections import deque
from concurrent.futures import wait
from contextlib import contextmanager
from functools import partial
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx

from branch_verify import choose
from dense_archive import cache_file
from dictionary_attention import FirstLayerRound, FirstLayerTable
from grouped_metal import finish_rows, qkv_rows
from grouped_verify import make_tails, paths
from live_kv import LiveRows, used_rows
from native import DEFAULT_MODEL, LAYERS
from packed_archive import HEAD_ROW, segment_path
from prefetch_head import PrefetchHead
from priority_cache import prepare
from priority_verify import PriorityReader
from segment_metal import TILE, TILE_CHOICES, feed, feed_tiles
from staged_dense import decoder, head
from unified_head import read_into


def _raw_read(path, head, n, start, buf):
    with path.open("rb", buffering=0) as stream:
        stream.seek((head * n + start) * HEAD_ROW)
        read_into(stream, buf)
    return len(buf)


def _chunks(x):
    # Keep each matrix projection within the tested 16-row Metal kernel.
    return (slice(i, i + 16) for i in range(0, x.shape[0], 16))


def _project(x, block, offsets):
    if x.shape[0] <= 16:
        return qkv_rows(x, block, offsets)
    parts = [qkv_rows(x[s], block, offsets[s]) for s in _chunks(x)]
    return tuple(mx.concatenate(group, axis=0) for group in zip(*parts, strict=True))


def _finish(x, y, block):
    if x.shape[0] <= 16:
        return finish_rows(x, y, block)
    return mx.concatenate([finish_rows(x[s], y[s], block) for s in _chunks(x)], axis=0)


class SegmentRing:
    """Consume slots in strict layer/head/position order.

    Only the caller touches MLX arrays. File workers fill disjoint, fixed
    buffers and the caller synchronizes the GPU before reusing each slot.
    """

    def __init__(
        self,
        archive,
        pool,
        table,
        ahead=3,
        *,
        tiled=False,
        large=False,
        tracker=None,
        bank=None,
        table_verify=False,
        tile_rows=TILE,
    ):
        self.single_exp = large
        self.feed = feed
        self.tracker, self.bank = tracker, bank
        self.archive = archive
        self.pool = pool
        self.table = table
        self.table_verify = table_verify
        self.first = None
        self.reused = []
        self.n = archive.size
        self.packed = hasattr(archive, "segments")
        if self.packed:
            sizes = {s["rows"] for s in archive.segments}
            if len(sizes) != 1 or self.n != len(archive.segments) * next(iter(sizes)):
                raise ValueError("Expected uniform, complete segments")
            self.size = next(iter(sizes))
        else:
            self.size = 16384
        if self.size % 64 or not 64 <= self.size <= 131072 or not 2 <= ahead <= 8:
            raise ValueError("Bad segment or buffer count")
        self.buffers = [
            [mx.zeros((self.size, 128), mx.uint16) for _ in range(2)]
            for _ in range(ahead)
        ]
        mx.eval(self.buffers)
        self.views = [[memoryview(v).cast("B") for v in pair] for pair in self.buffers]
        if any(x.readonly for row in self.views for x in row):
            raise RuntimeError("This MLX runtime lacks writable unified buffers")
        self.pending = deque()
        self.parts = tuple(
            (l, h, j)
            for l in range(1 if table_verify else 0, LAYERS)
            for h in (0, 1)
            for j in range(0, self.n, self.size)
        )
        self.index = len(self.parts)
        self.wait_s = 0.0
        if tiled or large:
            self.set_tile_rows(tile_rows)

    def set_tile_rows(self, tile_rows):
        """Select a tile length between complete scans, never during one."""
        if self.pending or self.index != len(self.parts) or self.first is not None:
            raise RuntimeError("Finish verification before changing tile size")
        if tile_rows not in TILE_CHOICES:
            raise ValueError("Unsupported Metal tile length")
        self.feed = partial(feed_tiles, single_exp=self.single_exp, tile_rows=tile_rows)

    def _fill(self, slot):
        if self.index == len(self.parts):
            return
        part = self.parts[self.index]
        layer, h, start = part
        self.index += 1
        tasks = []
        self.pending.append((part, slot, tasks))
        size = min(self.n - start, self.size) * HEAD_ROW
        for j, key in enumerate("kv"):
            buf = self.views[slot][j][:size]
            if self.packed:
                path = segment_path(self.archive.root, start, layer, h, key)
                task = self.pool.submit(self.archive.read_file, path, size, buf)
            else:
                path = cache_file(self.archive.root, layer, key)
                task = self.pool.submit(_raw_read, path, h, self.n, start, buf)
            tasks.append(task)

    def prime(self, archive, n):
        if (
            self.pending
            or self.index != len(self.parts)
            or archive is not self.archive
            or n != self.n
        ):
            raise RuntimeError("Incomplete or mismatched scan")
        if self.table_verify:
            if self.first is not None:
                raise RuntimeError("Previous first-layer round was not verified")
            self.first = FirstLayerRound(self.table)
        self.index = 0
        for i in range(len(self.buffers)):
            self._fill(i)
        return self.first.draft if self.table_verify else self.table.attend

    def close(self):
        for _, _, tasks in self.pending:
            wait(tasks)
        self.pending.clear()
        self.first = None
        mx.synchronize()

    def _borrow(self, layer, h, start):
        part, slot, tasks = self.pending[0]
        if part != (layer, h, start) or len(tasks) != 2:
            raise ValueError("Incorrect segment order")
        t = perf_counter()
        count = min(self.size, self.n - start)
        read = sum(task.result() for task in tasks)
        self.wait_s += perf_counter() - t
        self.archive.bytes_read += count * HEAD_ROW * 2
        if self.packed:
            self.archive.packed_read += read
        return tuple(v[:count].view(mx.bfloat16) for v in self.buffers[slot])

    def attend(self, layer, h, q, tk, tv, lengths):
        if len(lengths) != q.shape[0] or not all(
            1 <= x <= tk.shape[1] for x in lengths
        ):
            raise ValueError("Invalid causal path length")
        lens = mx.array(lengths, mx.int32)
        state = None
        for start in range(0, self.n, self.size):
            k, v = self._borrow(layer, h, start)
            if self.tracker is not None:
                self.tracker.collect(layer, h, start, k, v, q)
            state = self.feed(q, k, v, tk, tv, lens, state, start + self.size >= self.n)
            mx.eval(state)
            mx.synchronize()
            _, slot, _ = self.pending.popleft()
            self._fill(slot)
        return state

    def verify(self, model, cache, nodes):
        path, lens = paths(nodes, limit=32)
        if self.tracker is not None:
            self.tracker.begin()
        base = cache[0].offset - self.n
        sizes = [base + size for size in lens]
        offsets = mx.array(sizes, mx.int32) + self.n - 1
        x = model.embed_tokens(mx.array([t[0] for _, t in nodes], mx.int32))
        tails = []
        for l, (b, c) in enumerate(zip(model.layers, cache, strict=True)):
            q, k, v = _project(x, b, offsets)
            pair = make_tails(c.tail, (k, v), path)
            tails.append(pair)
            if l == 0 and self.table_verify:
                if self.first is None:
                    raise RuntimeError("Missing first-layer round")
                y = self.first.verify(q, pair, sizes)
                self.reused.append(self.first.hits)
                self.first = None
                x = _finish(x, y, b)
                mx.eval(x, pair)
                continue
            pieces = []
            for h in range(2):
                qh = q[:, h * 6 : (h + 1) * 6]
                pieces.append(
                    self.attend(l, h, qh, pair[0][:, h], pair[1][:, h], sizes)
                )
            if self.tracker is not None:
                self.tracker.apply(l, self.bank)
            x = _finish(x, mx.concatenate(pieces, axis=1), b)
            mx.eval(x, pair)
        if self.index != len(self.parts) or self.pending:
            raise RuntimeError("Did not consume every segment")
        scores, chosen = choose(
            model, [x[i][None, None] for i in range(len(nodes))], nodes
        )
        keep = sizes[chosen]
        updated = [
            SimpleNamespace(
                offset=self.n + keep,
                tail=tuple(
                    mx.contiguous(a[chosen : chosen + 1, :, :keep]) for a in pair
                ),
            )
            for pair in tails
        ]
        mx.eval([e.tail for e in updated])
        if self.tracker is not None:
            self.tracker.finish()
        return scores, updated, chosen


class _LazyBlocks:
    """Load a decoder block on first use and retain it across draft rounds.

    The prompt workspace can finish retiring while the first proposal
    runs. Loading the entire model before this point can overlap the
    temporary prompt buffers in the macOS process footprint.
    """

    def __init__(self):
        self.loaded = []

    def __iter__(self):
        for i in range(LAYERS):
            if i == len(self.loaded):
                self.loaded.append(decoder(DEFAULT_MODEL, i))
                if i % 4 == 3:
                    mx.synchronize()
                    mx.clear_cache()
            yield self.loaded[i]


class SegmentReader(PriorityReader):
    """Stage prompt weights, then verify with the complete model resident."""

    overlap = False

    def __init__(
        self,
        archive,
        pool,
        ids,
        ahead=3,
        *,
        tiled=False,
        pipeline=False,
        large=False,
        band=0,
        rank_rows=0,
        table_verify=False,
        tile_rows=None,
    ):
        if tile_rows is not None and tile_rows not in TILE_CHOICES:
            raise ValueError("Unsupported Metal tile length")
        self.tile_rows = TILE if tile_rows is None else tile_rows
        if rank_rows not in (0, 32768, 65536):
            raise ValueError("Unsupported fused proposal size")
        self.table_verify = table_verify
        self.fused_rank = bool(rank_rows)
        large = large or self.fused_rank
        self.sample_rows = rank_rows or (65536 if large else 32768)
        if band not in (0, 4096, 16384) or (band and not large):
            raise ValueError("Expected a supported refresh band and wide proposals")
        self.large = large
        self.max_width = 32 if large else 16
        self.band = band
        self.tracker = None
        pipeline = pipeline or large
        self.pipeline = pipeline
        self.tiled = tiled or pipeline or tile_rows is not None
        if len(ids) != archive.size or not 2 <= ahead <= 8:
            raise ValueError("Expected the complete archived prefix")
        self.archive = archive
        self.pool = pool
        self.ahead = ahead
        model = head(DEFAULT_MODEL)
        model.layers = [decoder(DEFAULT_MODEL, 0)]
        self.table = FirstLayerTable(model, ids, unpadded=True)
        self.output = None

    def _prepare(self, ids, *, window=8):
        model = head(DEFAULT_MODEL)
        model.layers = (decoder(DEFAULT_MODEL, i) for i in range(LAYERS))
        self.wait_s = 0.0
        self.reused = []
        self.tracker = LiveRows(self.archive.size, self.band) if self.band else None
        if self.pipeline:
            with PrefetchHead(
                self.archive.size + len(ids), overlap=self.overlap
            ) as scratch:
                ready = prepare(
                    self.archive,
                    model,
                    ids,
                    first_table=self.table,
                    prefetch=scratch,
                    factor=self.sample_rows // 32768,
                    fused=self.fused_rank,
                    window=window,
                    tracker=self.tracker,
                )
        else:
            ready = prepare(
                self.archive, model, ids, first_table=self.table, window=window
            )
        # PriorityReader invokes the first progress callback as soon as we
        # return. All digest checks and file workers must finish first.
        if hasattr(self.archive, "finish_prompt"):
            self.archive.finish_prompt()
        return ready

    @contextmanager
    def _workspace(self, capacity, bank):
        # Release the prompt workspace before loading all 28 blocks. Loading
        # weights here counts against decode throughput, including at step 2.
        mx.synchronize()
        gc.collect()
        mx.clear_cache()
        self.output = head(DEFAULT_MODEL)
        self.output.layers = []
        ring = None
        try:
            if self.tiled:
                self.output.layers = _LazyBlocks()
            else:
                for i in range(LAYERS):
                    self.output.layers.append(decoder(DEFAULT_MODEL, i))
                    if i % 4 == 3:
                        mx.synchronize()
                        mx.clear_cache()
            ring = SegmentRing(
                self.archive,
                self.pool,
                self.table,
                self.ahead,
                tiled=self.tiled,
                large=self.large,
                tracker=self.tracker,
                bank=bank,
                table_verify=self.table_verify,
                tile_rows=self.tile_rows,
            )
            yield ring
        finally:
            if ring is not None:
                ring.close()
                self.wait_s = ring.wait_s
                self.reused = ring.reused
            self.output = None
            mx.clear_cache()

    def _verify(self, work, cache, nodes):
        return work.verify(self.output, cache, nodes)

    def _layer_zero_bytes(self):
        raw = self.archive.size * 4 * HEAD_ROW
        if not hasattr(self.archive, "segments"):
            return raw, raw
        stored = sum(
            seg["layers"][0][key]["bytes"]
            for seg in self.archive.segments
            for key in ("0k", "0v", "1k", "1v")
        )
        return raw, stored

    def _expected_reads(self, rounds):
        raw, stored = super()._expected_reads(rounds)
        if self.table_verify:
            per_raw, per_stored = self._layer_zero_bytes()
            raw -= rounds * per_raw
            stored -= rounds * per_stored
        return raw, stored

    def generate(self, *args, **kwargs):
        try:
            result = super().generate(*args, **kwargs)
            refresh = self.tracker.history if self.tracker else []
        finally:
            self.tracker = None
        result.update(
            method="segment_tree",
            buffers=self.ahead,
            table_bytes=self.table.nbytes,
            dictionary_entries=self.table.distinct,
            first_layer_words=len(self.table.checked) * 2 * 128 * self.archive.size,
            read_wait_s=self.wait_s,
        )
        if self.tiled:
            result.update(
                method="tiled_tree", tile_rows=self.tile_rows, lazy_weights=True
            )
        if self.pipeline:
            result.update(method="pipeline_tree", prompt_buffers=2)
        if self.large:
            result.update(
                method="live_tree" if self.band else "large_tree",
                band=self.band,
                refresh=refresh,
                fresh_rows_used=used_rows(refresh, result["rounds"]),
                draft_rows_per_head=[2 * self.sample_rows, self.sample_rows],
            )
        if self.table_verify:
            if len(self.reused) != len(result["rounds"]):
                raise RuntimeError("Missing first-layer accounting")
            result["table_verification"] = {
                "bytes_per_round_saved": self._layer_zero_bytes()[1],
                "reused_per_round": self.reused,
            }
        if self.fused_rank:
            result["fused_rank"] = True
        return result
