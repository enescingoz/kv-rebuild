import itertools
import unittest
from unittest.mock import patch

from source_choice import answer, decide, prefer_wider
from test_turn_calendar import FIRST, LAST, NOW, Q, history


class ChoiceTests(unittest.TestCase):
    def test_every_nonempty_subset_and_ties(self):
        pool = [-2, 0, 1, 1]
        options = [
            ("answered", list(c))
            for n in range(1, 5)
            for c in itertools.combinations(pool, n)
        ] + [("unknown", []), ("invalid", [])]
        saved = 0
        for a, b in itertools.product(options, repeat=2):
            normal, wide = decide(False, a, b, pool, policy="compare")
            quick, more = decide(False, a, b, pool, policy="early")
            self.assertEqual(normal, quick)
            self.assertLessEqual(more, wide)
            saved += wide and not more
            self.assertEqual(decide(True, a, b, pool, policy="early"), ("gate", False))
        self.assertGreater(saved, 0)

    def test_fail_closed_on_bad_scores(self):
        for scores in ([], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                prefer_wider([0.5], scores)
        with self.assertRaises(ValueError):
            decide(False, ("answered", []), ("unknown", []), [2], policy="early")
        self.assertEqual(
            decide(
                False,
                ("invalid", []),
                ("answered", [-1]),
                [-1],
                policy="withhold_retry",
            ),
            ("withheld", True),
        )

    def setUp(self):
        self.data = history(
            *[
                (
                    FIRST,
                    [
                        ("user", f"I bought a kayak in city {i}."),
                        ("user", "I mailed a box."),
                    ],
                )
                for i in range(5)
            ],
            (NOW, [("user", "Future message.")]),
        )

    def run_choice(self, best):
        def compact(reader, records, date, question):
            self.assertEqual(len(records), 5)
            return {"status": "answered", "text": "kayak", "sources": [records[0]]}

        def wide(reader, records, date, question):
            return {"status": "answered", "text": "box", "sources": [records[1]]}

        def score(ranker, records, question):
            self.assertEqual(len(records), 10)
            self.assertTrue(all(r["session"] < 5 for r in records))
            return [float(i == best) for i in range(len(records))]

        with (
            patch("focused_qa.short_answer", return_value=("kayak", 1)),
            patch("cited_reader.ask", side_effect=compact),
            patch("bounded_citations.read", side_effect=wide) as read,
            patch("message_neural.relevance", side_effect=score),
        ):
            result = answer(None, None, *self.data, Q, LAST)
            self.assertEqual(read.call_count, int(result["expanded"]))
            self.assertIn(result["text"], result["sources"][0]["text"])
            return result

    def test_maximum_skips_generation(self):
        self.assertFalse(self.run_choice(0)["expanded"])

    def test_more_relevant_source_keeps_entire_reply(self):
        chosen = self.run_choice(1)
        self.assertTrue(chosen["expanded"])
        self.assertEqual(chosen["text"], "box")
        self.assertEqual(chosen["sources"][0]["turn"], 1)
        self.assertEqual(self.run_choice(9)["text"], "kayak")
