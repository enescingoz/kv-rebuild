"""The auditor must locate failures without disclosing text or trusting model citations."""

import unittest

from citation_audit import audit_row, summarize


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "question_id": "1",
            "question_type": "multi-session",
            "question": "Which two events?",
            "question_date": "later",
            "haystack_session_ids": list("abcdef"),
            "answer_session_ids": ["a", "b"],
            "haystack_sessions": [
                [{"role": "user", "content": "private", "has_answer": i < 2}]
                for i in range(6)
            ],
            "haystack_dates": ["early"] * 6,
        }
        self.items = [
            {"session": i, "turn": 0, "span": [i * 10, i * 10 + 4]} for i in range(5)
        ]
        self.sample = {
            "archive": 1,
            "question": self.row["question"],
            "date": "later",
            "records": [
                {**x, "role": "user", "text": "private", "date": "early"}
                for x in self.items
            ],
        }
        meta = {"type": "multi-session", "unanswerable": False}
        self.test = {
            **meta,
            "archive": 1,
            "sources": self.items[:2],
            "status": "answered",
            "all_sessions": True,
            "labelled_turns": True,
            "exact": False,
        }
        self.rank = {
            **meta,
            "methods": {"fused": {"sessions": list(range(5)), "own": 2}},
        }
        self.base = {**meta, "exact": True, "abstained": False}

    def score(self):
        return audit_row(self.row, self.sample, self.rank, self.test, self.base, 50)

    def test_partition(self):
        rows = [self.score()]
        self.test.update(
            sources=self.items[:1], all_sessions=False, labelled_turns=False
        )
        rows.append(self.score())
        del self.sample["records"][1]
        rows.append(self.score())
        self.rank["methods"]["fused"].update(sessions=[0, 2, 3, 4, 5], own=6)
        rows.append(self.score())
        self.assertEqual(
            [r["stage"] for r in rows],
            ["cited_turn", "uncited_turn", "missing_turn", "missing_session"],
        )
        self.assertNotIn("private", str(rows))
        self.assertEqual(sum(c["lost"] for c in summarize(rows).values()), 4)

    def test_unsupported_match(self):
        self.row["haystack_sessions"][1][0]["has_answer"] = False
        self.test.update(exact=True, labelled_turns=False)
        self.assertEqual(self.score()["stage"], "missing_turn")
        self.test.update(labelled_turns=True)
        with self.assertRaises(ValueError):
            self.score()

    def test_refusal_and_invalid_are_distinct(self):
        for data in (self.rank, self.test, self.base):
            data["unanswerable"] = True
        self.row["question_id"] = "1_abs"
        self.test.update(sources=[], status="unknown")
        unknown = self.score()
        self.test.update(status="invalid")
        counts = summarize([unknown, self.score()])["missing_answer"]
        self.assertEqual((counts["unknown"], counts["invalid"]), (1, 1))

    def test_different_turn_or_offset_fails(self):
        for change in [
            {"session": -1},
            {"turn": 1},
            {"span": [0, 7]},
            {"session": False},
        ]:
            self.test.update(sources=[{**self.items[0], **change}, self.items[1]])
            with self.assertRaises(ValueError):
                self.score()
        self.test["sources"] = self.items[:2]
        self.sample["records"][-1]["span"] = [40, 51]
        with self.assertRaises(ValueError):
            self.score()
