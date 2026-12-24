"""Sign, indexing and storage controls for query-time distance adjustment."""

import unittest
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from dense_reference import raw
from slow_keys import FACTOR, HISTORY, START, Recent, phases, rotate


class RotationTests(unittest.TestCase):
    def test_oldest_last_adjusted_and_recent(self):
        keys = np.zeros((1, 2, 9, 128), dtype=np.float32)
        keys[:, 0, :, :64] = 1
        keys[:, 1, :, 64:] = 1
        original = mx.array(keys).astype(mx.bfloat16)
        x = rotate(original, phases(8, 2))
        a = np.asarray(x.astype(mx.float32))
        np.testing.assert_array_equal(a[:, :, 6:], keys[:, :, 6:])
        np.testing.assert_array_equal(a[..., :START], keys[..., :START])
        np.testing.assert_array_equal(
            a[..., 64 : 64 + START], keys[..., 64 : 64 + START]
        )
        for i in (0, 5):
            for pair in (START, 63):
                angle = (6 - i) * (1 - 1 / FACTOR) * 1e6 ** (-pair / 64)
                self.assertAlmostEqual(
                    float(a[0, 0, i, pair + 64]),
                    np.sin(angle),
                    delta=abs(np.sin(angle)) * 0.005,
                )
                self.assertEqual(a[0, 0, i, pair + 64], -a[0, 1, i, pair])
        np.testing.assert_array_equal(np.asarray(original.astype(mx.float32)), keys)

    def test_identity_and_invalid(self):
        x = mx.random.normal((1, 2, 1024, 128)).astype(mx.bfloat16)
        np.testing.assert_array_equal(
            raw(x), raw(rotate(x, phases(1024, 64, factor=1)))
        )
        for params in ((512, 512, 1), (512, 0, 2), (512, 256, 0)):
            with self.assertRaises(ValueError):
                phases(*params)

    def test_recent_only_preserves_absolute_position(self):
        n = HISTORY + 5
        a = np.arange(n + 3)[None, None, :, None]
        view = Recent(SimpleNamespace(offset=n, update_and_fetch=lambda k, v: (a, a)))
        k, v = view.update_and_fetch(None, None)
        self.assertEqual(view.offset, n)
        self.assertEqual(k.shape[2], HISTORY + 3)
        self.assertEqual(k[0, 0, 0, 0], 5)
        np.testing.assert_array_equal(k, v)
