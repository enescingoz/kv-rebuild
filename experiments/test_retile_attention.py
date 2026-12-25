import unittest

from dense_reference import BLOCK
from retile_attention import OTHER, ROWS, SMALL, geometry


class RetileTests(unittest.TestCase):
    def test_absolute_causal_limit_for_every_query(self):
        for n in (ROWS, 4096, 1048576):
            for width in (BLOCK, OTHER, SMALL):
                tiles = list(geometry(n, width))
                self.assertEqual(len(tiles), ROWS // width)
                limits = [
                    end - (hi - row) + 1
                    for lo, hi, end in tiles
                    for row in range(lo, hi)
                ]
                self.assertEqual(limits, list(range(n - ROWS + 1, n + 1)))

    def test_incomplete_or_misaligned_window(self):
        for n, width in ((BLOCK, BLOCK), (ROWS + 1, OTHER), (ROWS, 0), (ROWS, 513)):
            with self.assertRaises(ValueError):
                list(geometry(n, width))
