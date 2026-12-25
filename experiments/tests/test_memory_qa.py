"""Synthetic checks for scoped evidence, abstention, ranking and string scoring."""

import unittest
from itertools import pairwise
from types import SimpleNamespace

import numpy as np

from cone import Tape
from conversation_index import SessionIndex, build
from longmemeval_qa import grade, summarize
from memory_qa import ConversationReader, evaluate, excerpts, fuse, units


class ConversationQA(unittest.TestCase):
    def test_response_scoring(self):
        self.assertTrue(evaluate("The glass!", "THE glass")["exact"])
        self.assertFalse(evaluate("10%", "10")["exact"])
        self.assertFalse(evaluate("-10", "10")["exact"])
        self.assertEqual(units("12.5%"), ["12.5%"])
        self.assertFalse(evaluate("New Jersey", "Jersey New")["contains"])
        self.assertTrue(evaluate("I chose New Jersey.", "New Jersey")["contains"])
        self.assertFalse(evaluate("Unknown reason", None)["abstained"])
        self.assertTrue(evaluate("Unknown.", None)["abstained"])
        self.assertEqual(evaluate("a a a", "a")["f1"], 0.5)

    def test_ties_are_stable_and_non_candidates_keep_their_order(self):
        self.assertEqual(fuse([3, 1, 2, 0], [0.0, 0.0, 0.0]), [3, 1, 2, 0])
        self.assertEqual(fuse([1, 2, 3, 4], [0.0, 3.0, 2.0])[-1], 4)
        with self.assertRaises(ValueError):
            fuse([1], [0.0, 1.0])

    def test_scoped_results_cannot_include_a_foreign_session(self):
        texts = ["Mon\nuser: blue", "Tue\nuser: red", "Wed\nuser: red"]
        tape = Tape.build([list(t.encode()) for t in texts])
        stops = np.cumsum([0] + list(map(len, texts))).tolist()
        spans = list(pairwise(stops))

        def encode(values):
            vec = np.zeros((len(values), 384))
            for i, v in enumerate(values):
                vec[i, int("red" in v)] = 1.0
            return vec

        blob = build(tape, spans, [(v, [v]) for v in texts], encode)

        class Stub:
            def _scores(self, prompts):
                return np.zeros(len(prompts))

        reader = ConversationReader(
            tape,
            SessionIndex(tape, blob),
            SimpleNamespace(decode=lambda xs, **kw: bytes(xs).decode()),
            SimpleNamespace(query=lambda q: encode([q])[0]),
            Stub(),
        )
        ranks, docs = reader.search("red", {"own": (0, 1), "mixed": (0, 3)})
        self.assertEqual(ranks["own"]["fused"], [0])
        self.assertEqual(ranks["mixed"]["fused"][0], 1)
        self.assertEqual(docs[0], texts[0])
        self.assertNotIn("red", docs[0])

    def test_grading_excludes_abstentions_and_removes_response_text(self):
        rows = []
        for i, absent in enumerate([True, False]):
            result = {
                "search_s": 0.0,
                "methods": {
                    k: {"answer": "Unknown" if absent else "red", "generation_s": 1.0}
                    for k in ("fused", "baseline")
                },
            }
            ranks = {
                scope: {"baseline": [0, 1], "fused": [1, 0]}
                for scope in ("own", "mixed")
            }
            label = {
                "answer": "red",
                "question_type": "colors",
                "question_id": "x_abs" if absent else "y",
                "haystack_session_ids": ["z", "a"],
                "answer_session_ids": ["a"],
            }
            rows.append(grade(result, ranks, i, label, 0))
        stats = summarize(rows)["all"]["fused"]
        self.assertEqual(stats["n"], 1)
        self.assertEqual(stats["correct_abstentions"], 1)
        self.assertEqual(stats["exact_with_sessions"], 1)
        self.assertNotIn("red", str(rows))

    def test_long_excerpt_boundary(self):
        msg = "Mon\nuser: fish\nassistant: " + "great " * 1000
        self.assertLessEqual(len(excerpts(msg, {}, max_chars=700)), 705)
