import unittest

import numpy as np

from .edit_delta import compare_suffix


class DeltaTest(unittest.TestCase):
    def test_wraparound(self):
        a = np.array([0, 65535, 256, 5], dtype=np.uint16)
        b = np.array([65535, 0, 257, 5], dtype=np.uint16)
        counts = compare_suffix(a, b)
        self.assertEqual(counts["equal_bytes"], 3)
        self.assertEqual(counts["bytes"], 8)

    def test_shape(self):
        with self.assertRaises(ValueError):
            compare_suffix(np.zeros(2, np.uint16), np.zeros(1, np.uint16))
