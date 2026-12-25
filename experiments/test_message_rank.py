"""Verify fixed budgets, authorized messages and label-free ordering."""

import json
import unittest
from pathlib import Path

from citation_audit import digest
from message_neural import combine, relevance
from message_rank import rank
from message_trial import compare, coverage, totals
from neural_excerpts import select as neural_select
from shortlist import select

DATA = Path(__file__).resolve().parents[1] / "runs" / "research"


def record(s, t, text, role="user"):
    return {
        "session": s,
        "turn": t,
        "role": role,
        "text": text,
        "span": [s * 100 + t, s * 100 + t + 1],
    }


class MessageTests(unittest.TestCase):
    def setUp(self):
        self.sessions = [3, 1, 0, 4, 2]
        self.records = [
            record(0, 0, "I liked the map"),
            record(1, 0, "I bought two pears."),
            record(3, 0, "I bought a pear."),
            record(3, 1, "One pear", "assistant"),
        ]
        self.q = "How many pears did I buy?"

    def test_neural_selection_preserves_citation_offsets(self):
        args = self.records, self.sessions, self.q
        best = neural_select(*args, [5, -1, 6, 3], 2)
        self.assertIs(best[0], self.records[0])
        self.assertIs(best[1], self.records[2])
        self.assertEqual(neural_select(*args, [0] * 4, 2), select(*args, 2))
        for scores in ([1, 2], [1, 2, 3, float("nan")]):
            with self.assertRaises(ValueError):
                neural_select(*args, scores, 2)
        with self.assertRaises(ValueError):
            neural_select(self.records, [1, 2], self.q, [0] * 4, 2)

    def test_pick_and_restore_order(self):
        self.assertEqual(
            rank(self.records, self.sessions, self.q, overlap_only=True), [2, 3, 1, 0]
        )
        selected = select(self.records, self.sessions, self.q, 3)
        self.assertEqual(selected, self.records[1:])
        self.assertEqual(rank(self.records, self.sessions, self.q)[0], 2)
        for limit in [True, 5, 0]:
            with self.assertRaises(ValueError):
                select(self.records, self.sessions, self.q, limit)
        with self.assertRaises(ValueError):
            select(self.records * 2, self.sessions, self.q, 1)

    def test_adjacent_reply_stays_in_its_session(self):
        items = [
            record(3, 0, "I like cycling"),
            record(3, 1, "Yes", "assistant"),
            record(1, 1, "Good", "assistant"),
        ]
        self.assertEqual(
            rank(items, self.sessions, "What did you say about cycling?")[1], 1
        )
        # A neighboring turn in a different conversation has no effect.
        alone = [items[0], items[2], record(1, 0, "Earlier", "assistant")]
        self.assertEqual(
            rank(alone, self.sessions, "What did you say about cycling?"), [0, 1, 2]
        )
        for obj in ({"session": 6}, {"turn": -1}, {"session": False}, {"role": "tool"}):
            with self.assertRaises(ValueError):
                rank([{**items[0], **obj}], self.sessions, self.q)
        for bad in ([], [0] * 5, range(6)):
            with self.assertRaises(ValueError):
                rank(self.records, bad, self.q)

    def test_answer_needs_both_sessions(self):
        row = {
            "question_id": "abc",
            "answer_session_ids": ["a", "d"],
            "haystack_session_ids": list("abcde"),
            "haystack_sessions": [[{"has_answer": True}, {"has_answer": False}]] * 5,
        }
        sample = {"records": self.records}
        trial = {"sources": self.records[2:], "labelled_turns": False}
        order = ([2, 1, 3, 0], [0, 2, 1, 3])
        self.assertFalse(coverage(row, self.records, [0, 3])["complete"])
        self.assertTrue(coverage(row, self.records, [0, 2])["complete"])
        results = compare(row, sample, trial, order)
        empty = compare(row, sample, {**trial, "sources": []}, order)
        self.assertEqual(empty["matched"]["count"], 0)
        self.assertTrue(empty["rank5"]["complete"])
        self.assertEqual(totals([results, empty])["matched"]["gained"], 1)
        with self.assertRaises(ValueError):
            coverage({**row, "question_id": "abc_abs"}, self.records, [0, 2])

    def test_pairs_restore_source_order(self):
        items = [record(i, 0, "x" * (14 - i)) for i in range(13)]
        scores = relevance(
            lambda pairs: [s.count("x") for _, s in pairs], items, self.q
        )
        self.assertEqual(scores, list(range(14, 1, -1)))
        neural, fused = combine([2, 0, 1], [1, 2, 2])
        self.assertEqual(neural, [2, 1, 0])
        self.assertEqual(fused[0], 2)
        with self.assertRaises(ValueError):
            combine([1, 1], [1, 2])
        with self.assertRaises(ValueError):
            relevance(lambda pairs: [float("nan")] * len(pairs), items, self.q)

    def test_published_counts(self):
        report = json.loads((DATA / "message-selection.json").read_bytes())
        for k, p in (
            ("rank_code", "message_rank"),
            ("script", "message_trial"),
            ("terms_code", "contrast_memory"),
        ):
            self.assertEqual(
                report["sha256"][k], digest(Path(__file__).with_name(p + ".py"))
            )
        trial = DATA / "retry-4b.json"
        self.assertEqual(report["sha256"]["trial"], digest(trial))
        rows = [
            r
            for r in json.loads(trial.read_bytes())["queries"]
            if not r["unanswerable"]
        ]
        m = sum(len(r["sources"]) for r in rows)
        self.assertEqual(
            (len(rows), m, report["excerpts"], report["excluded"]),
            (470, 2243, 15225, 30),
        )
        hit = sum(r["labelled_turns"] for r in rows)
        self.assertEqual(hit, 228)
        for key, count, complete in (
            ("model", m, 228),
            ("overlap", m, 248),
            ("matched", m, 242),
            ("overlap5", 2350, 336),
            ("rank5", 2350, 337),
            ("rank10", 4700, 376),
        ):
            scores = report["scores"][key]
            self.assertEqual((scores["count"], scores["complete"]), (count, complete))
            self.assertEqual(complete, hit + scores["gained"] - scores["lost"])
            self.assertLessEqual(scores["relevant"], count)
