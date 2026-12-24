"""The model can select a quote but cannot introduce an unsupported answer."""

import unittest

from quoted_reports import choose, extract, locate
from report_pairs import row, stamp
from report_reader import prediction


class Stub:
    def get(self, question, statement):
        return locate(statement, statement.split()[-1].rstrip("."))


class ExtractionTests(unittest.TestCase):
    def test_complete_literal(self):
        self.assertEqual(locate("Project uses C++.", '"C++"'), (13, 16))
        self.assertEqual(locate("Badge is dark blue.", "dark blue"), (9, 18))
        for body, value in [
            ("The badge is dark blue.", "red"),
            ("The cutoff is 142.", "42"),
            ("Chosen: blue, not blue.", "blue"),
            ("There is none.", "none"),
            ("The cutoff is 142.", "142. Done."),
        ]:
            self.assertIsNone(locate(body, value))

    def test_swaps(self):
        def ask(records, direction="last", cutoff=None):
            cutoff = cutoff or stamp(12)
            quotes = extract("Badge color?", records, cutoff, Stub(), None)
            choice = choose(records, cutoff, quotes, direction, "report_time")
            return prediction(records, choice)["text"]

        a = row(1, 8, "My badge is silver.")
        b = row(2, 9, "My badge is green.")
        echo = row(3, 10, "My badge is pink.", "assistant")
        self.assertEqual(ask([echo, b, a]), "green")
        self.assertEqual(ask([a, b, echo]), "green")
        self.assertEqual(ask([b, echo, a], "first"), "silver")
        self.assertEqual(ask([a, b, echo], cutoff=stamp(8)), "silver")
        self.assertEqual(ask([a, {**b, "date": a["date"]}]), "")
        self.assertEqual(ask([a, b, row(5, 10, "I retract my last report.")]), "")
        self.assertEqual(ask([a, b, row(5, 14, "I retract my last report.")]), "green")
        self.assertEqual(ask([echo]), "")
