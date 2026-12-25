import unittest

import numpy as np

from cone import PAGE, VOCAB, Tape
from edit_replay import replace


class EditTests(unittest.TestCase):
    def test_boundary_edits_match_rebuild_and_preserve_original(self):
        ids = np.zeros(2 * PAGE + 12, dtype="<u4")
        ids[PAGE : PAGE * 2] = np.random.default_rng(13).integers(0, VOCAB, PAGE)
        tape = Tape.build([ids])
        for at in (0, PAGE - 3, PAGE, 2 * PAGE - 1, len(ids) - 6):
            old = ids[at : at + 6]
            new = np.arange(1, 7)
            patched = replace(tape, at, old, new)
            expected = ids.copy()
            expected[at : at + 6] = new
            self.assertEqual(patched.data, Tape.build([expected]).data)
            np.testing.assert_array_equal(patched.read(0, len(ids)), expected)
            self.assertEqual(replace(patched, at, new, old).data, tape.data)
        np.testing.assert_array_equal(tape.read(0, len(ids)), ids)

    def test_refuse_stale_and_ambiguous_edits(self):
        tape = Tape.build([[10, 11, 12]])
        for args in [
            (0, [11], [20]),
            (1, [11], []),
            (0, [10], [True]),
            (1, [11], [-1]),
            (0, [10], [VOCAB]),
            (3, [13], [10]),
            (0, [10], [2, 3]),
            (-1, [10], [1]),
            (0.0, [10], [1]),
        ]:
            with self.assertRaises(ValueError):
                replace(tape, *args)
