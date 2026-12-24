"""The source continuation test must sample only positions outside the prefix."""

import unittest

import numpy as np

from page_holdout import LENGTHS, sample


class SyntheticTape:
    size = 4194304

    def read(self, start, end):
        return np.arange(start, end, dtype=np.uint32)


class SampleTests(unittest.TestCase):
    def test_determinism(self):
        rows = sample(SyntheticTape(), 262144, 2)
        self.assertEqual(rows, sample(SyntheticTape(), 262144, 2))
        self.assertEqual(len(rows), len(LENGTHS))
        taken = set()
        for (start, blocks), width in zip(rows.items(), LENGTHS, strict=True):
            self.assertGreaterEqual(start, 262144)
            self.assertEqual(
                blocks, [list(range(start, start + width)), [start + width]]
            )
            span = set(range(start, start + width + 1))
            self.assertFalse(taken & span)
            taken.update(span)

    def test_missing_suffix(self):
        with self.assertRaises(ValueError):
            sample(SyntheticTape(), 4194300, 2)
        with self.assertRaises(ValueError):
            sample(SyntheticTape(), 262144, 1)
