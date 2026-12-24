"""Check source, cutoff, ambiguity, date and reversal controls without a model."""

import unittest
from dataclasses import replace

from report_pairs import build, measure, row, stamp
from report_reader import POLICIES, Quote, decide, eligible, prediction


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.messages = [
            "My mug is jade.",
            "My mug is rust.",
            "My pen is red.",
            "My scarf is blue.",
        ]
        self.ids = [1, 22, 33, 44]
        self.days = [5, 17, 4, 18]
        self.rows = [
            row(i, d, s)
            for i, d, s in zip(self.ids, self.days, self.messages, strict=True)
        ]
        self.quotes = [
            Quote(0, 10, 14, 8.0, 5.0),
            Quote(1, 10, 14, 7.0, 4.0),
            Quote(2, 10, 13, 10.0, -4.0),
            Quote(3, 12, 16, 1.0, -7.0),
        ]

    def answer(self, records, quotes, direction="last", now=None):
        choice = decide(records, now or stamp(25), quotes, direction, "paired")
        return prediction(records, choice)["text"]

    def test_order_and_subject(self):
        self.assertEqual(self.answer(self.rows, self.quotes), "rust")
        self.assertEqual(self.answer(self.rows, self.quotes, "first"), "jade")
        for rev in (False, True):
            records, now = build(
                self.messages, self.days, self.ids, True, rev, "normal"
            )
            selected = [
                replace(x, index=3 - x.index if rev else x.index) for x in self.quotes
            ]
            self.assertEqual(self.answer(records, selected, now=now), "jade")
            self.assertEqual(self.answer(records, selected, "first", now), "rust")

    def test_refuse(self):
        self.assertEqual(self.answer(self.rows, []), "")
        rows, _ = build(self.messages, self.days, self.ids, False, False, "tie")
        self.assertEqual(self.answer(rows, self.quotes), "")
        rows, _ = build(self.messages, self.days, self.ids, False, False, "withdrawn")
        self.assertEqual(self.answer(rows, self.quotes, now=stamp(29)), "")
        self.assertEqual(self.answer(rows, self.quotes, now=stamp(27)), "rust")
        self.assertEqual(
            self.answer(rows, self.quotes, direction="first", now=stamp(29)), "jade"
        )
        with self.assertRaises(ValueError):
            self.answer(self.rows, self.quotes, now=stamp(6))

    def test_invalid_quote(self):
        for edit in (
            {"margin": float("nan")},
            {"end": 50},
            {"index": -1},
            {"start": 14},
        ):
            with self.assertRaises(ValueError):
                self.answer(self.rows, [replace(self.quotes[0], **edit)])

    def test_authority(self):
        rows, now = build(self.messages, self.days, self.ids, False, False, "before")
        self.assertEqual(set(eligible(rows, now)), {0, 2})
        self.assertEqual(set(eligible([*rows, rows[0]], now)), {0, 2})
        with self.assertRaises(ValueError):
            eligible([*rows, {**rows[0], "date": stamp(4)}], now)

    def test_scoring_order(self):
        item = {"reports": self.messages[:2], "answers": ["jade", "rust"]}
        rows = []

        def add(kind, control, flip, rev, direction, idx):
            response = (idx, item["answers"][idx]) if idx is not None else (None, "")
            rows.append(
                (kind, control, flip, rev, direction, {p: response for p in POLICIES})
            )

        for kind in ("question", "paraphrase"):
            for flip in (False, True):
                for rev in (False, True):
                    add(kind, "normal", flip, rev, "first", int(flip))
                    add(kind, "normal", flip, rev, "last", int(not flip))
                add(kind, "before", flip, False, "last", int(flip))
            for k in ("withdrawn", "missing", "tie"):
                add(kind, k, False, False, "last", None)
        scores = measure([item], [(self.days[:2], rows)])
        self.assertEqual(scores["paired"]["all_checks"], 1)
        rows[1][-1]["paired"] = (0, "rust")
        scores = measure([item], [(self.days[:2], rows)])
        self.assertEqual(scores["paired"]["all_checks"], 0)
        self.assertEqual(scores["paired"]["presentation_changes"], 1)
        self.assertEqual(scores["paired"]["wrong_report"], 1)
