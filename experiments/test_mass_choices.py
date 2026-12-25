import unittest

import numpy as np

from mass_choices import LAYERS, LENGTHS, TARGETS, compare, select


class CoverageTests(unittest.TestCase):
    def test_union_preserves_different_queries(self):
        table = np.array([[0.7, 0.02], [0.05, 0.8], [0.05, 0.08]])
        tail = np.array([0.2, 0.1])
        selected, actual = select(table, tail, 0.85)
        np.testing.assert_array_equal(selected, [True, True, False])
        np.testing.assert_allclose(actual, [0.95, 0.92])
        self.assertTrue(select(table, tail, 1.0)[0].all())
        self.assertFalse(select(table, tail, 0.1)[0].any())
        with self.assertRaises(ValueError):
            select(table, tail * 2, 0.9)
        with self.assertRaises(ValueError):
            select(table, tail, np.nan)

    def test_success_on_argmax_is_not_fidelity(self):
        ref = [{"token": i, "hash": "one"} for i in range(len(LENGTHS))]
        observed = [
            dict(r, hash="one" if t == 1 else "two") for r in ref for t in TARGETS
        ]
        costs = {t: [(1, 9, t)] * (len(ref) * 2 * LAYERS) for t in TARGETS}
        summary = compare(observed, ref, costs, 9 * 2 * LAYERS)
        self.assertEqual(summary["1.0"]["fraction"], 1)
        self.assertEqual(summary["0.9"]["ids"], len(ref))
        self.assertEqual(summary["0.9"]["full_records"], 0)
        observed[0]["hash"] = "changed"
        with self.assertRaises(ValueError):
            compare(observed, ref, costs, 9 * 2 * LAYERS)
