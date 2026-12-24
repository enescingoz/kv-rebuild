"""Check operand traces, time filtering and the blind scoring boundary."""

import json
import unittest
from dataclasses import replace

from operand_trial import FIXTURES, controls, integer, match
from operands import Similarity, Turn, execute, shortlist
from turn_calendar import timestamp


class OperandTest(unittest.TestCase):
    def setUp(self):
        self.now = "2024/03/19 (Tue) 14:00"
        self.q = "How many paintings did I buy in total?"
        self.rows = [
            Turn(i, 0, self.now, "user", body)
            for i, body in enumerate(
                ("I bought two paintings.", "I bought three more paintings.")
            )
        ]

    def test_sum(self):
        picked = shortlist(self.rows, self.q, self.now)
        self.assertEqual(controls(self.rows, self.now, self.q, picked), 3)
        result = execute(self.q, self.now, picked, Similarity())
        self.assertEqual(result.number, 5)
        self.assertEqual(result.values, ("2", "3"))
        for c in result.sources:
            self.assertEqual(
                self.rows[c.session].text[c.start : c.start + len(c.text)], c.text
            )

    def test_strict_role_and_time(self):
        pair = [
            replace(self.rows[0], role="assistant"),
            replace(self.rows[1], date="2024/03/19 (Tue) 14:01"),
        ]
        self.assertFalse(shortlist(pair, self.q, self.now))
        with self.assertRaises(ValueError):
            shortlist(
                [*self.rows, replace(self.rows[0], text="Wrong")], self.q, self.now
            )

    def test_duration(self):
        q = "How many days ago did I buy the bicycle?"
        turns = [replace(self.rows[0], text="Yesterday I bought my bicycle.")]
        result = execute(q, self.now, shortlist(turns, q, self.now), Similarity())
        self.assertEqual(result.number, 1)
        self.assertEqual(result.values, ("2024-03-18", "2024-03-19"))
        self.assertTrue(match(q, "1", "1 day"))
        self.assertFalse(match(q, "1", "1 week"))
        self.assertIsNone(integer("8 cakes", "apples"))
        self.assertIsNone(integer("at least 3", "times"))

    def test_synthetic_labels(self):
        cases = json.loads(FIXTURES.read_bytes())
        self.assertEqual(len(cases), 48)
        for r in cases:
            self.assertEqual(bool(r["support"]), r["answer"] is not None)
            for i in r["support"]:
                date, role, _ = r["turns"][i]
                self.assertEqual(role, "user")
                self.assertLessEqual(timestamp(date), timestamp(r["now"]))
