"""Cutoff, replay, scoring and source controls for the paired reader."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from contrast_memory_eval import digest
from test_dated_evidence import Characters
from test_turn_calendar import FIRST, NOW
from time_check import compare
from time_pack import inputs, sample, scripts
from time_trial import predict, row_hash, summarize, validate

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "research"


class Tokenizer(Characters):
    def encode_batch(self, texts, **kw):
        return [self.encode(t, **kw) for t in texts]


def example():
    return {
        "question": "What color is the kayak?",
        "question_date": NOW,
        "question_id": "one",
        "answer_session_ids": ["s2"],
        "answer": "purple",
        "haystack_dates": [FIRST, NOW[:-2] + "01", NOW, FIRST, FIRST, FIRST],
        "haystack_sessions": [
            [{"role": "user", "content": text, "has_answer": i == 2}]
            for i, text in enumerate(
                (
                    "I went swimming.",
                    "My kayak color is yellow.",
                    "My kayak color is purple.",
                    "I had soup.",
                    "I visited the lake.",
                    "I played tennis.",
                )
            )
        ],
        "haystack_session_ids": ["s" + str(i) for i in range(6)],
    }


def answer(job, source):
    j = next(j for j, r in enumerate(job[2]["records"]) if r["session"] == source)
    return {
        "row_hash": row_hash(job),
        "status": "answered",
        "indices": [j],
        "text": "purple",
        "retried": False,
    }


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.row = example()
        args = inputs(self.row)
        self.case = sample(Tokenizer(), *args)
        late, self.other, _ = compare(Tokenizer(), self.case, *args)
        self.assertEqual(late, 1)
        self.jobs = [("restricted", 0, self.case), ("control", 0, self.other)]

    def test_cutoff_and_untrusted_fields(self):
        self.assertEqual(set(self.case["hits"]), {0, 2, 3, 4, 5})
        self.assertIn(1, self.other["hits"])
        self.assertEqual(self.other["date"], NOW)
        self.assertNotIn("has_answer", json.dumps(inputs(self.row)))
        self.row["answer"] = "other"
        self.row["haystack_sessions"][1] = [{"role": "user", "content": "future!"}]
        self.assertEqual(sample(Tokenizer(), *inputs(self.row)), self.case)
        corrupted = deepcopy(self.case)
        corrupted["records"][0]["span"] = (1, 2)
        with self.assertRaisesRegex(ValueError, "decoy"):
            compare(Tokenizer(), corrupted, *inputs(self.row))

    def test_control_is_separate_and_scored_on_original_turns(self):
        a, b = self.jobs
        results = summarize([self.row], self.jobs, [answer(a, 2), answer(b, 1)])
        x = results["results"]["restricted"]["eligible"]
        y = results["results"]["all_dates"]["eligible"]
        self.assertEqual(
            (x["exact_marked"], y["exact_marked"], y["cited_later"]), (1, 0, 1)
        )
        self.assertEqual((x["all_sessions"], x["shown_marked"], x["marked"]), (1, 1, 1))
        changes = results["paired"]["eligible"]
        self.assertEqual(
            (changes["changed_replies"], changes["changed_citation_turns"]), (0, 1)
        )
        self.row["answer_session_ids"] = ["s1"]
        z = summarize([self.row], self.jobs, [answer(a, 2), answer(b, 1)])
        self.assertEqual(z["results"]["restricted"]["late"]["exact_marked"], 0)
        self.assertEqual(z["results"]["restricted"]["missing"]["rows"], 0)

    def test_malformed_and_empty_histories_are_not_refusals(self):
        self.row["question_id"] = "one_abs"
        for n in (0, 1, 4):
            case = sample(
                Tokenizer(), "q", NOW, [FIRST] * n, self.row["haystack_sessions"][:n]
            )
            with patch("time_trial.read") as call:
                self.assertEqual(
                    predict(None, ("restricted", 0, case))["status"],
                    "insufficient_history",
                )
                call.assert_not_called()
        job = self.jobs[0]
        for mode in ("invalid", "unknown"):
            resp = {
                "indices": [],
                "sources": [],
                "text": "",
                "status": mode,
                "retried": mode == "invalid",
            }
            with patch("time_trial.read", return_value=resp):
                result = summarize([self.row], [job], [predict(None, job)])
            self.assertEqual(
                result["results"]["restricted"]["missing"]["unknown"],
                int(mode == "unknown"),
            )

    def test_reject_misbound_predictions_and_future_hits(self):
        a, b = self.jobs
        for altered in (b, ("restricted", 1, self.case)):
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                validate(altered, answer(a, 2))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize([self.row], [a, a], [answer(a, 2), answer(a, 2)])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize([self.row], [a], [])
        swapped = ("restricted", 0, self.other)
        with self.assertRaisesRegex(ValueError, "scope"):
            summarize([self.row], [swapped], [answer(swapped, 1)])
        self.row["haystack_sessions"][2][0]["content"] = "Something else."
        with self.assertRaisesRegex(ValueError, "source"):
            summarize([self.row], [a], [answer(a, 2)])

    def test_published_preflight(self):
        pack = json.loads((RUNS / "strict-pack.json").read_bytes())
        checked = json.loads((RUNS / "strict-check.json").read_bytes())
        self.assertEqual(pack["scripts"], scripts())
        self.assertEqual(checked["script"], digest(HERE / "time_check.py"))
        self.assertEqual(pack["pack"], checked["pack"])
        self.assertEqual(
            (checked["reconstructed"], checked["decoy_sessions"]), (500, 1475)
        )
        self.assertEqual(
            (checked["changed_chats"], checked["newly_available"]), (59, 6)
        )
