"""Integrity, fork isolation and shape checks for disk-backed native attention."""

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from dense_archive import FORMAT, DenseArchive, ForkLayer, cache_file, verify_scores
from dense_reference import digest, probe_sizes, raw
from native import LAYERS


class DiskTests(unittest.TestCase):
    def create(self, root):
        info = {"tokens": 7}
        hashes = []
        for layer in range(LAYERS):
            row = []
            for j, key in enumerate(("k", "v")):
                path = cache_file(root, layer, key)
                (np.arange(7 * 2 * 128, dtype="<u2") + 100 * layer + j).tofile(path)
                row.append(digest(path))
            hashes.append(row)
        (root / "manifest.json").write_text(
            json.dumps({"format": FORMAT, "identity": info, "layer_sha256": hashes})
        )
        return DenseArchive(root, info)

    def test_slice_exact_head_offsets_and_read_count(self):
        with tempfile.TemporaryDirectory() as d:
            archive = self.create(Path(d))
            got = archive.load(3, 4)
            for i, x in enumerate(got):
                expected = np.arange(7 * 2 * 128).reshape(1, 2, 7, 128) + 300 + i
                np.testing.assert_array_equal(raw(x), expected[:, :, :4])
            self.assertEqual(archive.bytes_read, 4 * 2 * 2 * 128 * 2)
            for length in [-1, 0, 8]:
                with self.assertRaises(ValueError):
                    archive.load(1, length)

    def test_two_branches_do_not_modify_the_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            archive = self.create(Path(d))
            a, b = (ForkLayer(archive, 0, 3) for _ in range(2))
            k = mx.ones((1, 2, 1, 128), dtype=mx.bfloat16)
            v = k * 3
            a.update_and_fetch(k, v)
            a1, a2 = a.update_and_fetch(v, k)
            b1, b2 = b.update_and_fetch(v, k)
            self.assertEqual((a.offset, b.offset), (5, 4))
            np.testing.assert_array_equal(raw(a1)[:, :, :3], raw(b1)[:, :, :3])
            np.testing.assert_array_equal(raw(a2)[:, :, :3], raw(b2)[:, :, :3])
            self.assertTrue(mx.all(a1[:, :, 3:4] == k).item())
            self.assertTrue(mx.all(b1[:, :, 3:4] == v).item())
            self.assertEqual(a.tail[0].shape[2], 2)
            self.assertEqual(b.tail[0].shape[2], 1)
            DenseArchive(Path(d), {"tokens": 7})

    def test_wrong_metadata_or_damaged_cache_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            archive = self.create(root)
            with self.assertRaises(ValueError):
                DenseArchive(root, {"tokens": 6})
            path = cache_file(root, 0, "v")
            path.write_bytes(bytes(path.stat().st_size))
            with self.assertRaises(ValueError):
                DenseArchive(root, {"tokens": 7})
            path.write_bytes(b"")
            with self.assertRaises(ValueError):
                archive.load(0, 1)

    def test_coverage_and_mismatch(self):
        self.assertEqual(probe_sizes(1024), [512])
        self.assertEqual(probe_sizes(131072), [8192, 32768, 65536, 98304, 130560])
        with self.assertRaises(ValueError):
            verify_scores([], [])
        with self.assertRaises(ValueError):
            verify_scores([1], [1, 2])
        self.assertEqual(
            verify_scores([1, 2, 3], [1, 3, 3]),
            {"compared": 3, "matches": 2, "first_mismatch": 1},
        )
