"""Check that the live reader uses the same decisions as the saved comparisons."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from compact_qa import answer, replay
from test_turn_calendar import FIRST, LAST, NOW, Q, history


class CompactTests(unittest.TestCase):
    def setUp(self):
        self.data = history(
            *[
                (
                    FIRST,
                    [
                        ("user", f"I bought a kayak today in city {i}."),
                        ("user", "I mailed a box."),
                    ],
                )
                for i in range(5)
            ],
            (NOW, [("user", "I sold the kayak.")]),
        )
        self.args = (None, *self.data, Q, LAST)
        self.hits = [0, 1, 2, 3, 4]

    def test_unknown_does_not_expand(self):
        with (
            patch(
                "cited_reader.ask",
                return_value={"status": "unknown", "text": "", "sources": []},
            ) as ask,
            patch("bounded_citations.read") as fallback,
        ):
            out = answer(*self.args, hits=self.hits, check_first=False)
            self.assertEqual(out["status"], "unknown")
            self.assertFalse(out["expanded"])
            self.assertEqual(len(ask.call_args.args[1]), 5)
            fallback.assert_not_called()

    def test_source_identity_survives_expansion(self):
        def reply(reader, records, date, q):
            self.assertEqual(len(records), 10)
            return {"status": "answered", "text": "box", "sources": [records[1]]}

        with (
            patch("cited_reader.ask", return_value={"status": "invalid"}) as ask,
            patch("bounded_citations.read", side_effect=reply),
        ):
            out = answer(*self.args, hits=self.hits, check_first=False)
            self.assertEqual(len(ask.call_args.args[1]), 5)
            self.assertTrue(out["expanded"])
            self.assertEqual(out["status"], "answered")
            tape, tok, *_ = self.data
            (item,) = out["sources"]
            self.assertEqual(
                tok.decode(tape.read(*item["span"]).tolist()), item["text"]
            )

    def test_no_future_access_or_answer_after_refusal(self):
        with (
            patch("cited_reader.ask") as ask,
            patch("focused_qa.short_answer", return_value=("Unknown", 1)),
        ):
            for hits in ([0, 1, 1, 2, 3], [0, 1, 2, 3, 5]):
                with self.assertRaises(ValueError):
                    answer(*self.args, hits=hits)
            self.assertEqual(answer(*self.args, hits=self.hits)["status"], "unknown")
            ask.assert_not_called()

    def test_report_reproducible_without_private_data(self):
        root = Path(__file__).resolve().parents[1] / "runs/research"
        result = replay(root)
        self.assertEqual(result, json.loads((root / "compact-qa.json").read_bytes()))
        self.assertEqual(result["expansions"], 65)
        self.assertEqual(result["expansions_with_gate"], 34)
        choices = result["methods"]["expand_on_invalid"]
        for mode, expected in [("cited", (161, 98, 7)), ("short_first", (156, 95, 16))]:
            row = choices[mode]
            self.assertEqual(
                (row["exact"], row["exact_cited"], row["correct_refusal"]), expected
            )
            self.assertEqual(
                row["guesses"] + row["correct_refusal"] + row["invalid_missing"], 30
            )
