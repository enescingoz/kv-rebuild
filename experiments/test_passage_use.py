"""Check that withholding removes complete rows without shifting rotary positions."""

import unittest
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from passage_use import BLOCK, POSITIONS, WIDTH, Withheld, compare, omission, score


class PassageTests(unittest.TestCase):
    def test_omit_preserves_suffix_and_history_coordinates(self):
        n = 4 * BLOCK
        rows = mx.arange(n + WIDTH)[None, None, :, None]
        cache = SimpleNamespace(
            offset=n, update_and_fetch=lambda k, v: (rows, rows + 11)
        )
        view = Withheld(cache, 1)
        k, v = view.update_and_fetch(rows[:, :, :WIDTH], rows[:, :, :WIDTH])
        self.assertEqual(view.offset, n)
        ref = np.r_[0:BLOCK, 2 * BLOCK : n + WIDTH]
        np.testing.assert_array_equal(np.asarray(k).reshape(-1), ref)
        np.testing.assert_array_equal(np.asarray(v).reshape(-1), ref + 11)
        with self.assertRaises(ValueError):
            Withheld(cache, 4)

    def test_fixed_controls(self):
        omitted = set()
        for i, pos in enumerate(POSITIONS):
            source = omission(i, "without_source")
            neighbor = omission(i, "without_neighbor")
            self.assertEqual(source, neighbor + 1)
            self.assertEqual((pos - WIDTH) // BLOCK, source)
            self.assertEqual(pos // BLOCK, source)
            self.assertIsNone(omission(i, "full"))
            omitted.update((source, neighbor))
        self.assertEqual(len(omitted), 16)

    def test_margin_tie_and_sign(self):
        model = SimpleNamespace(
            norm=lambda x: x, embed_tokens=SimpleNamespace(as_linear=lambda x: x)
        )
        x = mx.array([[[3, 5, 5]]], dtype=mx.bfloat16)
        self.assertEqual(score(model, x, 1)["margin"], 0)
        self.assertEqual(score(model, x, 0)["margin"], -2)
        d = {"without_neighbor": {"margin": 3}, "without_source": {"margin": -4}}
        self.assertEqual(compare(d, "margin"), 7)
