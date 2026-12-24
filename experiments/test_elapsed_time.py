"""Exercises date interpretation and conservative routing without model weights."""

import unittest
from datetime import date

from elapsed_time import answer, resolve

NOW = "2024/03/12 (Tue) 14:00"
FIRST = "2024/03/01 (Fri) 12:00\n"
LAST = "2024/03/10 (Sun) 12:00\n"


class CalendarTests(unittest.TestCase):
    def test_relative_year_and_leap_boundaries(self):
        d = date(2024, 3, 1)
        for spelling, expected in (
            ("yesterday", date(2024, 2, 29)),
            ("2 weeks ago", date(2024, 2, 16)),
            ("last Friday", date(2024, 2, 23)),
            ("December 31st", date(2023, 12, 31)),
            ("29th of February", date(2024, 2, 29)),
            ("March 1, 2021", date(2021, 3, 1)),
        ):
            self.assertEqual(resolve(spelling, d), expected)
        self.assertEqual(resolve("a month ago", date(2024, 3, 31)), date(2024, 2, 29))

    def test_event_pair_and_evidence_offsets(self):
        text = (
            FIRST
            + "User: I ordered a telescope yesterday.\n\n"
            + LAST
            + "User: I visited the lake today."
        )
        a = answer(
            "How many days passed between the day I ordered a telescope and the day I visited the lake?",
            NOW,
            text,
        )
        self.assertEqual(a["text"], "10 days")
        for event, term, doc in zip(
            a["events"], ("telescope", "lake"), (FIRST, LAST), strict=True
        ):
            self.assertIn(term, text[event["start"] : event["end"]])
            self.assertTrue(text[event["header"] :].startswith(doc))

    def test_same_date_repeated_and_missing(self):
        q = "How many days ago did I buy a kayak?"
        first = FIRST + "User: I bought a kayak today.\n"
        self.assertEqual(answer(q, NOW, first + first)["text"], "11 days")
        self.assertIsNone(
            answer(q, NOW, first + LAST + "User: I bought a kayak today.")
        )
        self.assertIsNone(
            answer(q, NOW, FIRST + "Assistant: You bought a kayak today.")
        )
        self.assertIsNone(answer(q, NOW, FIRST + "User: I bought a kayak."))
        self.assertIsNone(answer(q, NOW, FIRST + "User: I didn't buy a kayak today."))
        self.assertIsNone(answer(q, NOW, FIRST + "User: I bought a bicycle today."))
        self.assertIsNone(
            answer(q, NOW, FIRST + "User: I bought a kayak on March 41st.")
        )

    def test_rounding_and_unrelated_question(self):
        x = FIRST + "User: I bought a kayak yesterday."
        self.assertIsNone(answer("How many weeks ago did I buy a kayak?", NOW, x))
        self.assertIsNone(answer("How many days a week do I paddle?", NOW, x))
        self.assertIsNone(answer("What color is my kayak?", NOW, x))
