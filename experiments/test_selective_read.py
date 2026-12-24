"""Exercise physical omission, exact page recovery and integrity checks."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from selective_read import BYTES, PAGE, WIDTH, install, restore


class SelectiveTests(unittest.TestCase):
    def test_read(self):
        rng = np.random.default_rng(908)
        k = np.zeros((16, PAGE, WIDTH), dtype="<u2")
        v = rng.integers(0, 65536, size=k.shape, dtype=np.uint16)
        k[0, :, 0] = 0x4300
        k[1, :, 0] = 0x3F80
        out = np.empty_like(k)
        value = np.empty_like(k)
        q = np.zeros((6, WIDTH), dtype=np.float32)
        q[:, 0] = 1
        suffix = np.zeros((2, WIDTH), dtype=np.float32)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data"
            meta = install(path, memoryview(k).cast("B"), memoryview(v).cast("B"))

            def read(gap):
                out.fill(123)
                value.fill(321)
                return restore(
                    path,
                    meta,
                    memoryview(out).cast("B"),
                    memoryview(value).cast("B"),
                    q,
                    suffix,
                    1.0,
                    gap,
                )

            total, skipped = read(200)
            self.assertEqual(total, path.stat().st_size)
            self.assertEqual(skipped, 0)
            np.testing.assert_array_equal(out, k)
            np.testing.assert_array_equal(value, v)
            used, skipped = read(8)
            self.assertLess(used, total)
            self.assertEqual(skipped, 13)
            np.testing.assert_array_equal(out[[0, 1, 15]], k[[0, 1, 15]])
            np.testing.assert_array_equal(value[[0, 1, 15]], v[[0, 1, 15]])
            self.assertTrue(np.all(out[2:15] == k[1, 0]))
            self.assertFalse(value[2:15].any())
            # A page outside the read set may be corrupt. This is a query
            # integrity test only. A complete validation has to read it again.
            with path.open("r+b") as f:
                f.seek(int(meta[2]["pos"]))
                old = f.read(1)
                f.seek(-1, 1)
                f.write(bytes([old[0] ^ 1]))
            self.assertEqual(read(8), (used, skipped))
            with self.assertRaises(ValueError):
                read(200)

    def test_invalid_length(self):
        with self.assertRaises(ValueError):
            install(None, bytearray(BYTES - 1), bytearray(BYTES - 1))
