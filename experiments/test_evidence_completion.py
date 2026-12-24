"""Check authorization, adjacency, prompt limits and deduplication by turn."""

import unittest
from types import SimpleNamespace

from evidence_completion import budgeted, candidates, full_turns, tokens


class Characters:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(map(ord, text)))

    def encode_batch(self, texts, add_special_tokens=False):
        return [self.encode(t) for t in texts]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(map(chr, ids))


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.tok = Characters()
        self.date = "2024/03/01 (Fri) 12:00"
        self.later = "2024/03/02 (Sat) 12:00"
        self.q = "What did you suggest for the bicycle?"
        self.messages = [
            {"role": "user", "content": "The bicycle has a flat tire."},
            {"role": "assistant", "content": "Use a patch kit."},
            {"role": "user", "content": "bicycle" * 150 + "!"},
        ]
        self.records = full_turns(
            self.tok, [self.date], [self.messages], [0], self.date
        )

    def test_cost(self):
        limit = tokens(self.tok, self.records[:2], self.date, self.q)
        picked = budgeted(self.tok, self.records, self.date, self.q, limit)
        self.assertEqual(picked, self.records[:2])
        self.assertLessEqual(tokens(self.tok, picked, self.date, self.q), limit)
        with self.assertRaises(ValueError):
            budgeted(self.tok, [], self.date, self.q, 0)

    def test_scope(self):
        with self.assertRaises(ValueError):
            full_turns(self.tok, [self.later], [self.messages], [0], self.date)
        with self.assertRaises(ValueError):
            list(candidates(self.records, [1], self.q, self.date, True))
        with self.assertRaises(ValueError):
            list(
                candidates(
                    [{**self.records[0], "date": self.later}],
                    [0],
                    self.q,
                    self.date,
                    False,
                )
            )

    def test_turns(self):
        self.assertEqual(len(self.records), 4)
        for linked in (True, False):
            result = list(candidates(self.records, [0], self.q, self.date, linked))
            self.assertEqual(sorted(r["turn"] for r in result), [0, 1, 2])
            own = list(
                candidates(self.records, [0], "What did I repair?", self.date, linked)
            )
            self.assertEqual(sorted(r["turn"] for r in own), [0, 2])
