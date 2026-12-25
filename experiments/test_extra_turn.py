"""Check that the extra message has comparable size, provenance and position."""

import unittest

from extra_turn import choose


class ExtraTurnTests(unittest.TestCase):
    def setUp(self):
        text = ["red dog bed", "cat dog bed", "marked", "cat dog bed", "red big cat"]
        self.row = {
            "haystack_sessions": [
                [
                    {"content": x, "role": "user", "has_answer": i == 2}
                    for i, x in enumerate(text)
                ]
            ],
            "haystack_dates": ["day"],
        }
        self.items = [
            {"session": 0, "turn": i, "text": x, "role": "user", "date": "day"}
            for i, x in enumerate(text)
        ]
        self.original = {"records": self.items}
        self.clean = {
            "records": [self.items[2]],
            "question": "red big cat",
            "hits": [0],
        }

    def test_largest_gap(self):
        pair = choose(self.row, self.clean, self.original)
        self.assertEqual([(slot, count) for _, slot, count in pair], [(1, 1), (1, 3)])
        self.assertEqual([p["records"][1]["turn"] for p, _, _ in pair], [3, 4])
        self.assertEqual(len(self.clean["records"]), 1)

    def test_clipped_marked_message(self):
        self.original["records"] = [dict(self.items[2], text="mark")]
        self.assertIsNone(choose(self.row, self.clean, self.original))

    def test_unmatched_pairs(self):
        for positions in [[0, 1, 2], [1, 2, 4]]:
            with self.assertRaises(ValueError):
                choose(
                    self.row,
                    self.clean,
                    {"records": [self.items[i] for i in positions]},
                )
        self.items[4]["text"] = "red"
        with self.assertRaises(ValueError):
            choose(self.row, self.clean, self.original)

    def test_unverified_text(self):
        self.items[4]["text"] = "forged"
        with self.assertRaises(ValueError):
            choose(self.row, self.clean, self.original)
