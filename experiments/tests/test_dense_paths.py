"""Verify that speculative and shared branches cannot see unrequested positions."""

import unittest

import mlx.core as mx
import numpy as np

from dense_archive import ForkLayer
from dense_batch import LayerView
from dense_draft import rollback, verified_length
from dense_extend import JoinedArchive


class Fake:
    def __init__(self, base, n):
        self.size = n
        self.start = base
        self.reads = 0

    def load(self, layer, prefix):
        self.reads += 1
        k = mx.arange(self.start, self.start + prefix).reshape(1, 1, -1, 1)
        return k, k + 100


class DiskViews(unittest.TestCase):
    def test_segments_are_joined_in_time_order(self):
        x, y = Fake(0, 5), Fake(5, 3)
        view = JoinedArchive(x, y)
        for n in (2, 5, 6, 8):
            k, v = view.load(0, n)
            np.testing.assert_array_equal(np.asarray(k).ravel(), np.arange(n))
            np.testing.assert_array_equal(np.asarray(v).ravel(), 100 + np.arange(n))
        self.assertEqual(y.reads, 2)
        with self.assertRaises(ValueError):
            view.load(0, 9)

    def test_short_branch_cannot_see_other_positions(self):
        disk = Fake(0, 20)
        slab = LayerView(disk, 12)
        slab.select(1)
        with self.assertRaises(ValueError):
            slab.load(1, 13)
        with self.assertRaises(ValueError):
            slab.load(2, 5)
        self.assertEqual(slab.load(1, 6)[0].shape[2], 6)
        self.assertEqual(slab.load(1, 12)[1].shape[2], 12)
        self.assertEqual(disk.reads, 1)
        slab.clear()
        with self.assertRaises(ValueError):
            slab.load(1, 6)

    def test_stop_on_first_error_even_if_next_token_agrees(self):
        scores = [{"token": i} for i in range(4)]
        self.assertEqual(verified_length(scores, [0, 1, 2]), 4)
        self.assertEqual(verified_length(scores, [0, 7, 2]), 2)
        self.assertEqual(verified_length(scores, [9, 1, 2]), 1)
        with self.assertRaises(ValueError):
            verified_length(scores, [1])
        tier = ForkLayer(Fake(0, 10), 0, 5)
        k = mx.array([6, 7, 8]).reshape(1, 1, 3, 1)
        tier.update_and_fetch(k, k)
        rollback([tier], 1)
        self.assertEqual(tier.offset, 6)
        correction = mx.array([99]).reshape(1, 1, 1, 1)
        new, _ = tier.update_and_fetch(correction, correction)
        self.assertEqual(new.flatten().tolist(), [0, 1, 2, 3, 4, 6, 99])
