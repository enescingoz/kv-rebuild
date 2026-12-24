"""Check coverage bounds against exhaustive small page selections."""

import itertools
import unittest

import numpy as np

from page_mass import PAGE, distribution, minimum, profile


class CoverageTests(unittest.TestCase):
    def test_enumerated(self):
        rng = np.random.default_rng(9870)
        subsets = np.asarray(list(itertools.product((0, 1), repeat=6)))
        for _ in range(25):
            mass = rng.random((6, 3))
            mass /= mass.sum(0)
            need = rng.random(3)
            prices = rng.integers(2, 127, size=6)
            covered = subsets[((subsets @ mass) >= need).all(1)]
            self.assertLessEqual(minimum(mass, need), covered.sum(1).min())
            self.assertLessEqual(
                minimum(mass, need, prices), (covered @ prices).min() + 1e-9
            )

    def test_fraction(self):
        mass = np.array([[0.8], [0.2]])
        self.assertEqual(minimum(mass, [0.5]), 1)
        self.assertAlmostEqual(minimum(mass, [0.5], [80, 10]), 40.0)
        self.assertAlmostEqual(minimum(mass, [0.5], [8, 40]), 5.0)
        self.assertEqual(minimum(mass, [0.0]), 0.0)

    def test_suffix(self):
        keys = np.zeros((2 * PAGE + 1, 2))
        keys[-1, 0] = 1000
        prob = distribution(keys, np.ones((6, 2)), 1.0)
        scores = profile(prob, 2 * PAGE, [25, 50])
        for group in scores.values():
            self.assertTrue(all(x == 0 for x in group.values()))
        with self.assertRaises(ValueError):
            minimum([[1.0]], [1.0], [0])

    def test_specific_head(self):
        mass = np.array([[0.91, 0], [0, 0.35], [0, 0.35], [0, 0.3]])
        self.assertEqual(minimum(mass, [0, 0.99]), 3)
