"""Exercise the public-data evaluator without network access, models or real chats."""

import unittest
from types import SimpleNamespace

import numpy as np

from cone import Tape
from conversation_index import SessionIndex, build
from longmemeval import groups, prepare, required_rank, score, summarize


class Bytes:
    def encode_batch(self, texts, *, add_special_tokens):
        return [SimpleNamespace(ids=list(t.encode())) for t in texts]


def embed(turns):
    x = np.zeros((len(turns), 384))
    for i, text in enumerate(turns):
        x[i, int("coffee" in text)] = 1
    return x


def story(i):
    return {
        "haystack_dates": ["Mon", "Wed"],
        "haystack_sessions": [
            [{"content": f"coffee {i}", "role": "user", "has_answer": True}],
            [{"content": f"tea {i}", "role": "assistant"}],
        ],
        "answer_session_ids": ["one", "two"],
        "haystack_session_ids": ["one", "two"],
    }


class ConversationTests(unittest.TestCase):
    def test_labels_cannot_change_packed_input(self):
        row = story(0)

        def ingest():
            return [
                (ids.tolist(), turns)
                for ids, turns in prepare(
                    Bytes(), row["haystack_dates"], row["haystack_sessions"]
                )
            ]

        expected = ingest()
        row["haystack_sessions"][0][0]["has_answer"] = False
        row["haystack_sessions"][1][0]["has_answer"] = True
        self.assertEqual(ingest(), expected)
        self.assertEqual(expected[0][1], ["coffee 0"])
        self.assertEqual(expected[1][1], [])
        self.assertEqual(bytes(expected[0][0]), b"Mon\nuser: coffee 0\n")

    def test_partial_distractors_and_wrap_around(self):
        rows = [story(i) for i in range(5)]
        length = sum(
            len(x)
            for x, _ in prepare(
                Bytes(), rows[0]["haystack_dates"], rows[0]["haystack_sessions"]
            )
        )
        for extra in (0, 1, length - 1):
            seen = []
            for tape, spans, users, tests in groups(rows, Bytes(), 2 * length + extra):
                self.assertEqual(tape.size, 2 * length + extra)
                self.assertEqual(spans[-1][1], tape.size)
                self.assertEqual(len(users), len(spans))
                if extra:
                    self.assertEqual(users[-1], [])
                for i, lo, hi in tests:
                    seen.append(i)
                    self.assertEqual(hi - lo, 2)
                    self.assertEqual(users[lo], [f"coffee {i}"])
            self.assertEqual(seen, list(range(5)))

    def test_score_requires_every_session_in_own_history(self):
        row = story(0)
        ranks = {"hybrid": [0, 4, 3, 2, 1]}
        got = score(row, 2, {"hybrid": [2, 3]}, ranks)
        self.assertEqual(got, {"original": {"hybrid": 2}, "pooled": {"hybrid": 4}})
        with self.assertRaises(ValueError):
            required_rank([0, 1, 2], row, 2)
        row["haystack_session_ids"] = ["one", "one", "two"]
        self.assertEqual(required_rank([1, 0, 2], row, 0), 3)
        r = {
            "type": "test",
            "rank_ms": 1.1,
            "read_ms": 2.1,
            "read_tokens": 10,
            "original": {"bm25": 1, "dense": 6, "hybrid": 5},
            "pooled": {"bm25": 3, "dense": 11, "hybrid": 10},
        }
        stats = summarize([r])
        self.assertEqual(stats["all"]["original"]["bm25"], [1, 1, 1])
        self.assertEqual(stats["all"]["pooled"]["hybrid"], [0, 0, 1])

    def test_reopen_restrict_and_reread(self):
        tape = Tape.build([[0, 1, 2, 3, 4, 5]])
        docs = [("coffee cake", ["tea"]), ("milk", ["tea", "coffee"]), ("tea", [])]
        spans = [(0, 2), (2, 4), (4, 6)]
        blob = build(tape, spans, docs, embed)
        idx = SessionIndex(tape, blob)
        dense = idx.semantic(embed(["coffee"])[0])
        got = idx.rank("coffee", dense)
        self.assertEqual(got["bm25"][0], 0)
        self.assertEqual(got["dense"][0], 1)
        self.assertEqual(got["hybrid"][0], 1)
        self.assertEqual(idx.rank("tea", dense, 1, 3)["bm25"].tolist(), [2, 1])
        self.assertEqual(tape.read(*idx.span(1)).tolist(), [2, 3])
        with self.assertRaises(ValueError):
            SessionIndex(Tape.build([[1, 2, 3, 4, 5, 6]]), blob)
        with self.assertRaises(ValueError):
            SessionIndex(tape, b"X" * 32 + blob[32:])
        with self.assertRaises(ValueError):
            build(tape, spans, docs[:-1], embed)
