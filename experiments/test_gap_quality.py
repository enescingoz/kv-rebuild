"""The position offset never creates dummy attention rows or overlapping branches."""

import unittest
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from gap_bands import BANDS, BandShift
from gap_quality import BLOCK, HISTORY, OFFSETS, POSITIONS, N, Shifted, plan


class GapTests(unittest.TestCase):
    def test_shifts_do_not_change_visible_length(self):
        for n in (0, HISTORY):
            z = SimpleNamespace(shape=(1, 2, n + BLOCK, 128))
            prefix = (
                SimpleNamespace(offset=n, update_and_fetch=lambda k, v, z=z: (z, z))
                if n
                else None
            )
            x = SimpleNamespace(shape=(1, 2, BLOCK, 128))
            cache = Shifted(prefix, N - BLOCK)
            k, v = cache.update_and_fetch(x, x)
            self.assertEqual(cache.offset, N - BLOCK)
            self.assertEqual(k.shape[2], n + BLOCK)
            self.assertIs(v, cache.values)
            with self.assertRaisesRegex(ValueError, "One block"):
                cache.update_and_fetch(x, x)
        for p in (-1, HISTORY - 1, N - BLOCK + 1):
            with self.assertRaisesRegex(ValueError, "gap"):
                Shifted(prefix, p)

    def test_all_positions_paired(self):
        cases = plan(POSITIONS)
        self.assertEqual(len(cases), 28)
        for i in OFFSETS:
            for pos in POSITIONS:
                self.assertEqual(
                    [n for j, p, n in cases if j == i and pos == p], [0, HISTORY]
                )
        for bad in ([], [0], [HISTORY, HISTORY], [N], [N - BLOCK, HISTORY]):
            with self.assertRaises(ValueError):
                plan(bad)

    def test_non_interleaved_rotary_pairs(self):
        x = mx.zeros((1, 1, 2, 128))
        for name, (lower, upper) in BANDS.items():
            rope = BandShift(lambda x, offset: x + offset, name)
            arr = np.asarray(rope(x, offset=N - BLOCK))
            self.assertTrue(np.array_equal(arr[..., :64], arr[..., 64:]))
            self.assertEqual(
                np.where(arr[0, 0, 0, :64] == HISTORY)[0].tolist(),
                list(range(lower, upper)),
            )
            self.assertTrue(np.all(np.asarray(rope(x, offset=HISTORY)) == HISTORY))
            self.assertEqual(rope.calls, 2)
