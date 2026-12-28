"""macOS tests for direct reads, with no MLX or model required."""

import shutil
import sys
import unittest
from tempfile import TemporaryFile

import numpy as np

from .gather import HotBlocks, Panel, Tables, kv_blocks


@unittest.skipUnless(
    sys.platform == "darwin" and shutil.which("clang"), "macOS and Clang required"
)
class GatherTest(unittest.TestCase):
    def test_discontiguous_block_reads_and_partial_tail(self):
        rng = np.random.default_rng(33)
        blocks = rng.integers(0, 65536, size=(153, 2, 2, 4, 256), dtype=np.uint16)
        sparse = np.r_[0:45, 49, 62, 101:131, 152]
        order = rng.choice(100, size=len(sparse), replace=False)
        with TemporaryFile() as f:
            blocks.tofile(f)
            f.flush()
            for workers in (1, 4, 16):
                result = np.zeros((2, 1, 2, 403, 256), dtype=np.uint16)
                expected = result.copy()
                kv_blocks(
                    f.fileno(), len(blocks), sparse, result, order, workers=workers
                )
                for i, d in zip(sparse, order, strict=True):
                    expected[:, 0, :, 4 * d : 4 * d + 4] = blocks[i]
                np.testing.assert_array_equal(result, expected)
            with self.assertRaises(ValueError):
                kv_blocks(f.fileno(), 153, [0, 1], result, [5, 5])
            with self.assertRaises(OSError):
                kv_blocks(f.fileno(), 153, [152], result, [100])
            with self.assertRaises(OSError):
                kv_blocks(f.fileno(), 153, [153], result)
            f.truncate(8191)
            with self.assertRaises(OSError):
                kv_blocks(f.fileno(), 153, [0], result)

    def test_exact_block_reuse(self):
        rng = np.random.default_rng(65006)
        data = rng.integers(0, 65536, size=(48, 2, 2, 4, 256), dtype=np.uint16)
        panel = np.zeros((2, 1, 2, 96, 256), np.uint16)
        with TemporaryFile() as f:
            data.tofile(f)
            f.flush()
            fd = f.fileno()
            hot = HotBlocks(fd, 12)
            order = []
            for i in range(80):
                ids = np.sort(rng.choice(48, size=i % 16 + 1, replace=False))
                dest = rng.choice(24, size=len(ids), replace=False)
                expected = panel.copy()
                hits = hot.hits
                if len(ids) <= 12:
                    for k in (a for a in ids if a in order):
                        hits += 1
                        order.remove(k)
                        order.append(k)
                    for k in ids:
                        if k not in order:
                            order.append(k)
                            order = order[-12:]
                for k, slot in zip(ids, dest, strict=True):
                    expected[:, 0, :, 4 * slot : 4 * slot + 4] = data[k]
                kv_blocks(
                    fd, len(data), ids, panel, dest, workers=(1, 4, 16)[i % 3], hot=hot
                )
                self.assertEqual(hot.hits, hits)
                np.testing.assert_array_equal(panel, expected)
            with self.assertRaises(ValueError):
                kv_blocks(fd + 1, len(data), [0], panel, [0], hot=hot)
            with self.assertRaises(ValueError):
                kv_blocks(fd, len(data), [0, 1], panel, [0, 0], hot=hot)
            with self.assertRaises(ValueError):
                alias = hot._slab.view(np.uint16).reshape(2, 1, 2, -1, 256)
                kv_blocks(fd, len(data), [0], alias, [0], hot=hot)
            with self.assertRaises(ValueError):
                kv_blocks(fd, len(data), [0], panel[:, :, :, :-1], [0], hot=hot)
            with self.assertRaises(OSError):
                kv_blocks(fd, len(data), [2, 2], panel, [0, 1], hot=hot)
            with self.assertRaises(OSError):
                kv_blocks(fd, len(data), [3, 2], panel, [0, 1], hot=hot)

    def test_failed_fill_drops_cache(self):
        buf = np.zeros((2, 1, 2, 8, 256), np.uint16)
        with TemporaryFile() as f:
            f.write(b"x" * 8192)
            f.flush()
            cache = HotBlocks(f.fileno(), 2)

            def read(ids):
                kv_blocks(f.fileno(), 2, ids, buf, list(range(len(ids))), hot=cache)

            read([0])
            with self.assertRaises(OSError):
                read([0, 1])
            f.seek(0)
            f.write(b"y" * 16384)
            f.flush()
            read([0, 1])
            self.assertEqual(cache.hits, 0)
            self.assertTrue(np.all(buf == 0x7979))
            read([0, 1])
            self.assertEqual(cache.hits, 2)

    def test_copied_rows_match_all_nine_parts(self):
        rng = np.random.default_rng(7262)
        values = [
            rng.integers(
                0, 65536, size=(11, 9, j + 2), dtype=np.uint16 if j % 3 else np.uint32
            )
            for j in range(9)
        ]
        source = Panel(values)
        rows = [10, 6, 0, 1, 4]
        slots = [2, 3, 6, 0, 4]
        for workers in (1, 4, 16):
            dest = Panel([np.zeros_like(x[:7]) for x in values])
            dest.copy_from(source, rows, slots, workers)
            for a, b in zip(values, dest.views, strict=True):
                np.testing.assert_array_equal(a[rows], b[slots])
                self.assertFalse(np.any(b[[1, 5]]))
        with self.assertRaises(ValueError):
            dest.copy_from(source, [2, 3], [1, 1])
        with self.assertRaises(ValueError):
            dest.copy_from(dest, rows, slots)
        with self.assertRaises(OSError):
            dest.copy_from(source, [11], [0])
        with self.assertRaises(OSError):
            dest.copy_from(source, [0], [7])
        with self.assertRaises(ValueError):
            dest.copy_from(Panel([x[:, :1].copy() for x in values]), [1], [0])

    def test_shard_parts_and_shared_slots(self):
        rng = np.random.default_rng(117)
        with TemporaryFile() as f:
            maps = []
            source = []
            for part in range(9):
                dtype = np.uint16 if part % 3 else np.uint32
                table = rng.integers(0, 65536, size=(256, 4, part + 2), dtype=dtype)
                f.write(b"nonaligned-header")
                maps.append(
                    (
                        None,
                        None,
                        f.fileno(),
                        f.tell(),
                        table.shape[1:],
                        "BF16" if dtype == np.uint16 else "U32",
                    )
                )
                source.append(table)
                table.tofile(f)
            f.flush()
            inp = Tables(maps)
            dest = Panel([np.zeros_like(x[:10]) for x in source])
            ids = [0, 3, 8, 254, 255]
            target = [1, 4, 8, 6, 0]
            for workers in (4, 12, 16):
                for view in dest.views:
                    view.fill(0)
                self.assertEqual(
                    inp.read(dest, ids, target, workers), len(ids) * dest.row_size
                )
                for a, b in zip(source, dest.views, strict=True):
                    np.testing.assert_array_equal(a[ids], b[target])
                    self.assertFalse(np.any(b[[2, 3, 5, 7, 9]]))
            with self.assertRaises(ValueError):
                inp.read(dest, ids, [0] * len(ids))
            with self.assertRaises(OSError):
                inp.read(dest, [256])
            with self.assertRaises(OSError):
                inp.read(dest, [255], [10])
            with self.assertRaises(OSError):
                inp.read(dest, [0], workers=0)
            f.truncate(f.tell() - 1)
            with self.assertRaises(OSError):
                inp.read(dest, [255])


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("clang"), "macOS")
class LayoutTest(unittest.TestCase):
    def test_lanes(self):
        from .gather import pair_layout
        from .pack import paired_mask

        rng = np.random.default_rng(912)
        for end in (4098, 4099, 4100, 100259, 524288, 1048575, 1048576):
            for _ in range(10):
                ids = np.array(
                    [
                        rng.choice((end - 1 + r) // 4, 512, replace=False)
                        for r in range(2)
                    ],
                    np.int32,
                )
                for a, b in zip(
                    pair_layout(ids, end), paired_mask(ids, end), strict=True
                ):
                    np.testing.assert_array_equal(a, b)
        ids = np.arange(1024, dtype=np.int32).reshape(2, 512) * 16
        for a, b in zip(pair_layout(ids, end), paired_mask(ids, end), strict=True):
            np.testing.assert_array_equal(a, b)
        for bad in (-1, 16, 262144):
            ids[0, 0] = bad
            with self.assertRaises(OSError):
                pair_layout(ids, end)

    def test_joint_lanes_and_visibility(self):
        from .gather import joint_layout

        rng = np.random.default_rng(7189)
        for rows in range(2, 9):
            for start in (4096, 4097, 4098, 4099, 100257, 524288, 1048576 - rows):
                ends = range(start + 1, start + 1 + rows)
                ids = np.array(
                    [rng.choice(t // 4, 512, replace=False) for t in ends], np.int32
                )
                blocks, dst, mask = joint_layout(ids, start + rows)
                src = (blocks[:, None] * 4 + np.arange(4)).ravel()[: len(dst)]
                self.assertEqual(len(set(dst)), len(dst))
                np.testing.assert_array_equal(src % 64, dst % 64)
                for lane in range(64):
                    self.assertTrue(np.all(np.diff(dst[dst % 64 == lane]) > 0))
                for i, t in enumerate(ends):
                    want = np.sort(ids[i])
                    if t % 4:
                        want = np.append(want, t // 4)
                    positions = (want[:, None] * 4 + np.arange(4)).ravel()
                    expected = positions[positions < t]
                    np.testing.assert_array_equal(src[mask[i, dst]], expected)
                    self.assertEqual(mask[i].sum(), len(expected))
        # Worst case. Every block maps to the same reduction lane.
        ids = np.arange(8 * 512, dtype=np.int32).reshape(8, 512) * 16
        _, _, mask = joint_layout(ids, 1048576)
        self.assertGreaterEqual(mask.shape[1], 8 * 512 * 64)
        ids[0, 13] = 1048576 // 4 - 1
        with self.assertRaises(OSError):
            joint_layout(ids, 1048576)
        for n in (1, 9):
            with self.assertRaises(ValueError):
                joint_layout(np.zeros((n, 512), np.int32), 8192)
