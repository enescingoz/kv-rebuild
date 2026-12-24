"""Page extrema can exclude a page only when every sharing query is weak."""

import unittest

import numpy as np

from page_effect import GROUP, PAGE, mask, ranks


class PageTests(unittest.TestCase):
    def test_sign_and_tail(self):
        prefix = 16 * PAGE
        k = np.zeros((prefix + 1, 3), dtype=np.float32)
        k[-1] = [125, 0, 0]
        k[1] = [-150, 0, 0]
        k[PAGE * 3] = [124, 0, 0]
        q = np.zeros((GROUP, 3), dtype=np.float32)
        q[:, 0] = 1
        q[-1, 0] = -1
        order, bounds = ranks(k, q, 1, prefix)
        self.assertEqual(list(order[:2]), [0, 3])
        self.assertEqual(bounds["below"]["88"], 14)
        self.assertEqual(bounds["below_by_box"], bounds["below"])
        self.assertEqual(mask(order, 1).sum(), 1)
        self.assertEqual(mask(order, 8).sum(), 8)
        self.assertTrue(mask(order, 1)[0])

    def test_box_can_overestimate(self):
        prefix = PAGE * 16
        k = np.zeros((prefix + 1, 2))
        k[:prefix:2, 0] = 140
        k[1:prefix:2, 1] = 140
        k[-1] = [110, 110]
        q = np.ones((GROUP, 2))
        _, bounds = ranks(k, q, 1, prefix)
        self.assertEqual(bounds["below"]["64"], 16)
        self.assertEqual(bounds["below_by_box"]["64"], 0)

    def test_reject_bad_page_plan(self):
        with self.assertRaises(ValueError):
            mask(np.zeros(16, dtype=np.int32), 8)
        with self.assertRaises(ValueError):
            mask(np.arange(17), 15)
        with self.assertRaises(ValueError):
            mask(np.arange(16), 16)


class GapTests(unittest.TestCase):
    def test_mixed_sign_and_private_suffix(self):
        from gapped_pages import box, skip_pages

        keys = np.zeros((8 * PAGE, 2), dtype=np.float32)
        q = np.ones((GROUP, 2), dtype=np.float32)
        q[-1, 1] = -1
        keys[PAGE, 1] = -100
        keys[PAGE * 3, 1] = 100
        keys[PAGE * 5, 0] = 90
        suffix = np.array([[120, 0]], dtype=np.float32)
        weak = skip_pages(box(keys), keys, suffix, q, 1.0, 24)
        self.assertEqual(
            weak.tolist(), [False, False, True, False, True, True, True, False]
        )
        exact = keys @ q.T
        maxima = np.maximum(exact.max(0), (suffix @ q.T).max(0))
        self.assertTrue(np.all(exact[np.repeat(weak, PAGE)] < maxima - 24))

    def test_zero_logit_gap(self):
        from gapped_pages import box, skip_pages

        keys = np.zeros((16 * PAGE, 2), dtype=np.float32)
        q = np.ones((GROUP, 2), dtype=np.float32)
        self.assertFalse(skip_pages(box(keys), keys, keys[:1], q, 1.0, 24).any())
        for bad in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                skip_pages(box(keys), keys, keys[:1], q, 1.0, bad)
