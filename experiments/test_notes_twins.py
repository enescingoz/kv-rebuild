"""A refusal alone and an ungrounded correct answer must both fail the pair."""

import unittest

from notes_twins import measure, requests, twins


class TwinTests(unittest.TestCase):
    def setUp(self):
        self.item = {
            "kind": "total",
            "date": "2024/06/10 (Mon) 15:00",
            "question": "How many shells did I find on both walks?",
            "records": [
                {"role": "user", "date": f"2024/06/0{i + 1} (Mon) 12:00", "text": text}
                for i, text in enumerate(
                    [
                        "Windy",
                        "Eight shells today.",
                        "Tide is in.",
                        "Sunny",
                        "Found one more shell.",
                        "I like the coast.",
                    ]
                )
            ],
            "remove": 5,
            "replacement": "I forgot how many I found today.",
            "sources": [2, 5],
            "answer": "9",
        }

    def check_pair(self, positive, negative="Unknown", clipped=False):
        replies = {
            (0, i, "direct"): {"seconds": 1, "reply": text, "truncated": clipped}
            for i, text in enumerate((positive, negative))
        }
        return measure([self.item], replies, "direct")

    def test_only_content_changes(self):
        left, right = twins(self.item)
        self.assertEqual(left["records"][4]["text"], self.item["records"][4]["text"])
        right["records"][4]["text"] = left["records"][4]["text"]
        self.assertEqual(left, right)
        reqs = list(requests([self.item]))
        self.assertEqual(len({x[0] for x in reqs}), 4)
        self.assertEqual(
            list(requests([dict(self.item, answer="secret", sources=[5])])), reqs
        )
        with self.assertRaises(ValueError):
            twins(dict(self.item, date="2024/06/04 (Tue) 12:00"))

    def test_require_both(self):
        ok = "Sources 5,2\nAnswer 9"
        self.assertEqual(self.check_pair(ok)["pairs"], 1)
        self.assertEqual(self.check_pair(ok, ok)["pairs"], 0)
        self.assertEqual(self.check_pair(ok, "uncertain")["invalid"], 1)
        self.assertEqual(self.check_pair(ok, clipped=True)["pairs"], 0)
        self.assertEqual(self.check_pair("Unknown")["pairs"], 0)
        self.assertEqual(self.check_pair("Sources 2\nAnswer 9")["pairs"], 0)
        self.assertEqual(self.check_pair("Sources 2,5,6\nAnswer 9")["pairs"], 0)
        self.assertEqual(self.check_pair("Sources 2,5\nAnswer 8")["pairs"], 0)
        self.assertEqual(self.check_pair("Sources 1,2\nAnswer 3")["example_copies"], 1)
