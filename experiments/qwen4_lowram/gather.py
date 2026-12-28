"""Optional parallel reads from unmodified shards into synchronized Metal buffers."""

import ctypes as ct
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def library():
    """Build our local C file in a private temporary directory, never in the model."""
    if sys.platform != "darwin":
        raise RuntimeError("Parallel reads require macOS libdispatch")
    source = Path(__file__).with_suffix(".c")
    with tempfile.TemporaryDirectory() as d:
        binary = Path(d) / "gather.dylib"
        subprocess.run(
            [
                "/usr/bin/clang",
                "-std=c11",
                "-dynamiclib",
                "-O3",
                str(source),
                "-o",
                str(binary),
            ],
            check=True,
        )
        lib = ct.CDLL(str(binary))
    ptr, size = ct.c_void_p, ct.c_size_t
    lib.block_index_bytes.argtypes = []
    lib.block_index_bytes.restype = size
    lib.reuse_kv.argtypes = [
        ptr,
        ptr,
        size,
        ct.c_int,
        size,
        ptr,
        ptr,
        size,
        ptr,
        size,
        size,
        ptr,
    ]
    lib.reuse_kv.restype = ct.c_int
    lib.joint_layout.argtypes = [ptr, size, size, ptr, ptr, ptr, ptr]
    lib.joint_layout.restype = ct.c_int
    lib.kv_rows.argtypes = [ct.c_int, size, ptr, ptr, size, ptr, size, size]
    lib.expert_rows.argtypes = [ptr, ptr, ptr, ptr, size, ptr, ptr, size, size]
    lib.copy_rows.argtypes = [ptr, ptr, ptr, ptr, ptr, size, size, size, size]
    for method in (lib.kv_rows, lib.expert_rows, lib.copy_rows):
        method.restype = ct.c_int
    return lib


def _ids(x):
    a = np.asarray(x)
    if (
        a.ndim != 1
        or a.dtype.kind not in "iu"
        or (a.size and (a.min() < 0 or a.max() >= 2**32))
    ):
        raise ValueError("Invalid row indices")
    return np.ascontiguousarray(a, dtype=np.uint32)


def _slots(dest, count):
    if dest is None:
        return None
    slots = _ids(dest)
    if len(slots) != count or len(np.unique(slots)) != count:
        raise ValueError("Expected a distinct destination per row")
    return slots


def _output(a):
    if (
        not isinstance(a, np.ndarray)
        or not a.flags.c_contiguous
        or not a.flags.writeable
    ):
        raise ValueError("Requires a writable contiguous destination")
    return a.ctypes.data


def _check(error):
    if error:
        raise OSError(error, os.strerror(error))


class HotBlocks:
    """One bounded LRU per open, immutable or append-only prefix file."""

    def __init__(self, fd, capacity):
        if not 1 <= capacity <= 8192:
            raise ValueError("Expected one to 8,192 block slots")
        self.fd = fd
        self._index = np.zeros(library().block_index_bytes() // 4, np.uint32)
        self._slab = np.empty((capacity, 8192), np.uint8)
        self.hits = 0

    def _read(self, rows, slots, available, view, workers):
        hits = ct.c_size_t()
        try:
            _check(
                library().reuse_kv(
                    self._index.ctypes.data,
                    self._slab.ctypes.data,
                    len(self._slab),
                    self.fd,
                    len(rows),
                    rows.ctypes.data,
                    slots.ctypes.data,
                    available,
                    _output(view),
                    view.shape[3],
                    workers,
                    ct.byref(hits),
                )
            )
        except BaseException:
            # A partial read must never expose a stale or incomplete hit.
            self._index.fill(0)
            raise
        self.hits += hits.value


def kv_blocks(fd, available, ids, view, dest=None, workers=8, *, hot=None):
    """Scatter complete K0/K1/V0/V1 blocks into a contiguous BF16 buffer."""
    if (
        view.dtype != np.uint16
        or view.ndim != 5
        or view.shape[:3] != (2, 1, 2)
        or view.shape[-1] != 256
    ):
        raise ValueError("Expected a two-head BF16 panel")
    if not 0 <= available <= 262144:
        raise ValueError("Invalid archive size")
    rows = _ids(ids)
    slots = _slots(dest, len(rows))
    if hot is not None:
        if fd != hot.fd or slots is None or view.shape[3] % 4:
            raise ValueError("Expected the original file and a complete block layout")
        if any(np.shares_memory(view, a) for a in (hot._slab, hot._index, rows, slots)):
            raise ValueError("KV output must have separate storage")
        if len(rows) <= min(4104, len(hot._slab)):
            return hot._read(rows, slots, available, view, workers)
    _check(
        library().kv_rows(
            fd,
            len(rows),
            rows.ctypes.data,
            None if slots is None else slots.ctypes.data,
            available,
            _output(view),
            view.shape[3],
            workers,
        )
    )


class Tables:
    """Nine original shard ranges, three for each projection."""

    def __init__(self, maps):
        if len(maps) != 9:
            raise ValueError("Expected nine tensors")
        self.fds = np.asarray([m[2] for m in maps], dtype=np.int32)
        self.starts = np.asarray([m[3] for m in maps], dtype=np.int64)
        self.shapes = tuple((m[4], m[5]) for m in maps)

    def read(self, panel, ids, dest=None, workers=4):
        if self.shapes != panel.shapes:
            raise ValueError("Wrong destination layout")
        rows = _ids(ids)
        slots = _slots(dest, len(rows))
        _check(
            library().expert_rows(
                self.fds.ctypes.data,
                self.starts.ctypes.data,
                rows.ctypes.data,
                None if slots is None else slots.ctypes.data,
                len(rows),
                panel.widths.ctypes.data,
                panel.pointers.ctypes.data,
                panel.capacity,
                workers,
            )
        )
        return len(rows) * panel.row_size


class Panel:
    """Own the views as long as the C pointers may be used."""

    def __init__(self, views):
        self.views = tuple(views)
        if len(self.views) != 9:
            raise ValueError("Expected nine expert tensors")
        cap = self.views[0].shape[0]
        dtypes = {np.dtype("uint16"): "BF16", np.dtype("uint32"): "U32"}
        if not 1 <= cap <= 256 or any(
            v.shape[0] != cap or v.dtype not in dtypes for v in self.views
        ):
            raise ValueError("Invalid projection panel")
        self.capacity = cap
        self.pointers = np.array([_output(v) for v in self.views], dtype=np.uintp)
        self.widths = np.array([v.nbytes // cap for v in self.views], dtype=np.uintp)
        self.row_size = int(self.widths.sum())
        self.shapes = tuple((v.shape[1:], dtypes[v.dtype]) for v in self.views)

    def copy_from(self, source, ids, dest, workers=4):
        """Copy nine components for each expert, without changing any bits."""
        rows = _ids(ids)
        slots = _slots(dest, len(rows))
        if slots is None or not len(rows) or source.shapes != self.shapes:
            raise ValueError("Invalid expert copy layout")
        if any(np.shares_memory(a, b) for a in self.views for b in source.views):
            raise ValueError("The prompt and the cache must use separate storage")
        _check(
            library().copy_rows(
                source.pointers.ctypes.data,
                self.pointers.ctypes.data,
                self.widths.ctypes.data,
                rows.ctypes.data,
                slots.ctypes.data,
                len(rows),
                source.capacity,
                self.capacity,
                workers,
            )
        )


def joint_layout(ids, end):
    """Place up to eight queries in one panel with independent causal masks."""
    if (
        ids.ndim != 2
        or ids.shape[1] != 512
        or ids.shape[0] not in range(2, 9)
        or ids.dtype != np.int32
        or not 4096 + ids.shape[0] <= end <= 1048576
    ):
        raise ValueError("Invalid joint layout")
    ids = np.ascontiguousarray(ids)
    rows = ids.shape[0]
    maximum = 513 * rows
    blocks = np.empty(maximum, np.int64)
    pos = np.empty(maximum * 4, np.int64)
    mask = np.empty(rows * maximum * 64, bool)
    sizes = np.empty(3, np.uint32)
    _check(
        library().joint_layout(
            ids.ctypes.data,
            rows,
            end,
            blocks.ctypes.data,
            pos.ctypes.data,
            mask.ctypes.data,
            sizes.ctypes.data,
        )
    )
    count, tokens, length = sizes
    return blocks[:count], pos[:tokens], mask[: rows * int(length)].reshape(rows, -1)


def pair_layout(ids, end):
    """Native equivalent of pack.paired_mask for two int32 selector rows."""
    if ids.shape != (2, 512):
        raise ValueError("Expected exactly two queries")
    return joint_layout(ids, end)
