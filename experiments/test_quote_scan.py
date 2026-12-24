"""Test exact continuation up to the first disagreement or end of scope."""

import random
import unittest
from unittest.mock import patch

import numpy as np

from quote_scan import PAGE, Match, Tape, scan


def tape(values):
    return Tape.build([np.asarray(values, dtype="<u4")])


def oracle(values, start, stop, cue, n):
    where = [
        i for i in range(start, stop - len(cue) + 1) if values[i : i + len(cue)] == cue
    ]
    same = []
    if where:
        for j in range(n):
            ends = [i + len(cue) + j for i in where]
            if max(ends) >= stop or len({values[a] for a in ends}) != 1:
                break
            same.append(values[ends[0]])
    return Match(len(where), where[0] if where else None, tuple(same))


class QuotationTests(unittest.TestCase):
    def test_conflict_missing_overlap_and_duplicate(self):
        ids = [1, 1, 1, 2, 3, 1, 1, 1, 2, 4, 9]
        cues = [[7], [1, 1, 1], [1, 1], [1, 1, 1], [2, 4], [9]]
        self.assertEqual(
            scan(tape(ids), cues, 4, start=0, stop=len(ids)),
            [
                Match(0, None, ()),
                Match(2, 0, (2,)),
                Match(4, 0, ()),
                Match(2, 0, (2,)),
                Match(1, 8, (9,)),
                Match(1, 10, ()),
            ],
        )

    def test_scope_and_early_stop(self):
        t = tape([7, 9, 8, 7, 9, 3])
        self.assertEqual(
            scan(t, [[7], [9], [8, 7]], 4, start=2, stop=5),
            [Match(1, 3, (9,)), Match(1, 4, ()), Match(1, 2, (9,))],
        )
        self.assertEqual(scan(t, [[7]], 4, start=0, stop=6), [Match(2, 0, (9,))])
        for bad in ([], [[]], [[1.0]], [[-1]]):
            with self.assertRaises(ValueError):
                scan(t, bad, 4, start=0, stop=5)
        with self.assertRaises(ValueError):
            scan(t, [[1]], 2, start=1, stop=7)

    def test_real_archive_page_boundary(self):
        data = [0] * (PAGE - 2) + [1, 2, 3, 4, 5, 6]
        t = tape(data)
        with patch.object(t.__class__, "read", wraps=t.read) as reader:
            values = scan(t, [[1, 2, 3], [2, 3], [3, 4]], 4, start=2, stop=len(data))
            self.assertEqual(reader.call_count, 2)
            self.assertEqual(
                values,
                [
                    Match(1, PAGE - 2, (4, 5, 6)),
                    Match(1, PAGE - 1, (4, 5, 6)),
                    Match(1, PAGE, (5, 6)),
                ],
            )

    def test_random_against_enumeration(self):
        rng = random.Random(319)
        for _ in range(25):
            vals = rng.choices(range(4), k=114)
            start = rng.randrange(0, 30)
            stop = rng.randrange(50, 115)
            limit = rng.randrange(1, 12)
            queries = [vals[i : i + rng.randrange(1, 15)] for i in range(0, 100, 4)]
            expected = [oracle(vals, start, stop, q, limit) for q in queries]
            with patch("quote_scan.PAGE", 16):
                self.assertEqual(
                    scan(tape(vals), queries, limit, start=start, stop=stop), expected
                )
