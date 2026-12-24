"""Literal coverage is a scoring diagnostic. It cannot pick a message for a reader."""

import unittest
from unittest.mock import patch

from memory_qa import units
from quote_coverage import contains, coverage


class QuoteTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertFalse(contains("312 dollars", units("12 dollars")))
        self.assertFalse(contains("12.5", units("12")))
        self.assertFalse(contains("I paid nothing", units("I paid no")))
        self.assertTrue(contains("I paid 12 dollars!", units("12 Dollars")))
        self.assertTrue(contains("I chose Montre\u0301al", units("Montréal")))
        with self.assertRaises(ValueError):
            contains("text", [])

    @patch("quote_coverage.shortlist", return_value=[0])
    def test_single_message(self, _):
        when = "2024/01/01 (Mon) 12:00"
        row = {
            "question_id": "test",
            "question": "Where?",
            "question_date": when,
            "haystack_dates": [when, "2024/01/03 (Wed) 12:00"],
            "haystack_session_ids": ["a", "b"],
            "answer_session_ids": ["a"],
            "answer": "red bicycle",
            "haystack_sessions": [
                [
                    {"role": "user", "content": "red", "has_answer": True},
                    {"role": "user", "content": "bicycle", "has_answer": True},
                ],
                [{"role": "user", "content": "red bicycle"}],
            ],
        }
        case = {
            "question": "Where?",
            "date": when,
            "hits": [0],
            "records": [{"session": 0, "turn": 0, "text": "red"}],
        }
        group, result = coverage(row, case)
        self.assertEqual(group, "eligible")
        self.assertEqual(result["history"], 0)
        row["answer"] = "bicycle"
        group, result = coverage(row, case)
        self.assertEqual(result["marked_history"], 1)
        self.assertEqual(result["pack"], 0)
        row["answer_session_ids"] = ["b"]
        self.assertEqual(coverage(row, case)[0], "late")
