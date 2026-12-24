"""Check retrieval against a token tape using no model files."""

import unittest
from copy import deepcopy

import numpy as np

from cone import Tape
from contrast_memory import ContrastIndex
from lexical_archive import index_history, measure, search
from test_dated_evidence import Characters


class ArchiveSearchTests(unittest.TestCase):
    def setUp(self):
        self.tok = Characters()
        self.dates = [str(i) for i in range(7)]
        self.sessions = [
            [{"role": "user", "content": body, "has_answer": i == 6}]
            for i, body in enumerate(
                ["cake", "snow", "beach", "trees", "silver", "farm", "My violin is red"]
            )
        ]
        self.tape, self.spans = self.archive()
        self.blob = index_history(self.sessions)
        self.index = ContrastIndex(self.blob)

    def archive(self):
        docs = []
        spans = []
        start = 0
        for date, turns in zip(self.dates, self.sessions, strict=True):
            ids = self.tok.encode(date + "\nuser: " + turns[0]["content"] + "\n").ids
            docs.append(np.asarray(ids, dtype="<u4"))
            spans.append((start, start + len(ids)))
            start += len(ids)
        return Tape.build(docs), spans

    def query(self):
        return search(
            self.tape,
            self.tok,
            self.spans,
            self.dates,
            self.sessions,
            self.index,
            "What color is my violin?",
        )

    def test_search_without_annotations(self):
        order, records, lexical, weighted = self.query()
        self.assertEqual(order[0], 6)
        self.assertEqual(len(records), 5)
        for indices in (lexical, weighted):
            selected = records[indices[0]]
            self.assertEqual(selected["session"], 6)
            self.assertEqual(
                self.tok.decode(self.tape.read(*selected["span"])), "My violin is red"
            )
        self.assertFalse(any("has_answer" in r for r in records))
        for session in self.sessions:
            session[0].pop("has_answer")
        self.assertEqual(index_history(self.sessions), self.blob)
        self.assertEqual(self.query(), (order, records, lexical, weighted))

    def test_scope_and_archive_mismatch(self):
        self.sessions[6][0]["content"] = "My violin is blue"
        with self.assertRaises(ValueError):
            self.query()
        self.index = ContrastIndex(index_history(self.sessions[:-1]))
        with self.assertRaises(ValueError):
            self.query()
        self.sessions[2][0]["role"] = "other"
        with self.assertRaises(ValueError):
            index_history(self.sessions)

    def test_absence_does_not_become_true_hit(self):
        plan = (0, *self.query())
        row = {
            "question_id": "one",
            "question_type": "test",
            "answer_session_ids": ["g"],
            "haystack_session_ids": list("abcdefg"),
            "haystack_sessions": self.sessions,
        }
        absent = deepcopy(row)
        absent.update(question_id="one_abs", answer_session_ids=[])
        counts, rows = measure([row, absent], [plan, plan])
        self.assertEqual(counts["positive"], 1)
        self.assertEqual(counts["overlap10"], 1)
        self.assertNotIn("coverage", rows[1])
