"""Compare full and one-head-at-a-time attention at MLX kernel boundaries."""

import unittest

import mlx.core as mx
import numpy as np

from attention_widths import compare, direct, sweep
from dense_heads import group_attention
from dense_reference import raw


class AttentionWidths(unittest.TestCase):
    def test_geometry_both_sides_of_128(self):
        for width in range(5, 10):
            for length in (127, 128, 129, 2048):
                with self.subTest(width=width, length=length):
                    (row,) = sweep([length - width], [width])
                    self.assertEqual(row["fixed_unequal"], 0)

    def test_noncontiguous_branch_and_distinct_groups(self):
        mx.random.seed(437)
        q = mx.random.normal((1, 7, 12, 128)).transpose(0, 2, 1, 3).astype(mx.bfloat16)
        k, v = [
            mx.random.normal((1, 2, 2200, 128)).astype(mx.bfloat16)[:, :, :2055]
            for _ in range(2)
        ]
        expected = raw(direct(q, k, v, 128**-0.5))
        actual = raw(compare(q, k, v, group_attention))
        self.assertFalse(np.array_equal(expected[:, :6], expected[:, 6:]))
        np.testing.assert_array_equal(expected, actual)
        with self.assertRaises(ValueError):
            group_attention(q, k, v, 128**-0.5)
