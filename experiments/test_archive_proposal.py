import unittest

import numpy as np

from archive_proposal import propose, replay


class DraftTests(unittest.TestCase):
    def test_longest_then_latest_complete_occurrence(self):
        past = np.array([3, 8, 4, 3, 8, 6, 1, 8, 5, 3, 8])
        self.assertEqual(propose(past, [3, 8], 2), [6, 1])
        self.assertEqual(propose(past, [8], 1), [5])
        self.assertEqual(propose(past, [9], 1), [])
        self.assertEqual(propose(past, [5], 3), [3, 8])

    def test_correction_and_bonus(self):
        past = np.array([1, 2, 3, 4, 5])
        self.assertEqual(replay(past, [1], [2, 3, 4, 6])["scans"], 1)
        self.assertEqual(replay(past, [1], [2, 7, 8, 9])["scans"], 3)
        self.assertEqual(replay(past, [7], [1])["accepted"], 0)
