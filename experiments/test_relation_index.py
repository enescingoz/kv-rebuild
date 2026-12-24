"""Check time, role, entity masking, ambiguity and identity of an index."""

import unittest
from dataclasses import replace
from hashlib import sha256

import numpy as np

from bridge_reader import Entry
from relation_index import Relations, build, masked
from test_turn_archive import Reader, Text
from turn_archive import Timeline, pack


class Toy:
    tok = Text()

    def __call__(self, texts):
        result = np.zeros((len(texts), 384), dtype=np.float32)
        for i, text in enumerate(texts):
            result[i, 0 if "chess" in text else 1] = 1.0
        return result


class RelationTests(unittest.TestCase):
    def setUp(self):
        self.q = "What color does my chess teacher wear?"
        self.early = "2024/01/01 (Mon) 15:00"
        self.now = "2024/01/05 (Fri) 15:00"
        self.later = "2024/01/09 (Tue) 15:00"
        self.original = Entry(self.early, "user", "My chess teacher is June.")
        self.new = Entry(self.now, "user", "I play chess with Fern.")
        self.base = [
            self.original,
            self.new,
            Entry(self.now, "user", "Fern wears orange."),
            Entry(self.now, "user", "My art teacher is Ember."),
            Entry(self.later, "user", "My chess teacher is Willow."),
            Entry(self.now, "assistant", "My chess teacher is Ash."),
        ]

    def make(self, entries):
        tok = Text()
        source = pack(tok, entries)
        self.archive = Timeline(tok, source)
        self.sha = sha256(source).hexdigest()
        self.model = Toy()
        self.idx = build(self.archive, self.sha, self.model)
        return Relations(self.archive, self.sha, self.idx, self.model)

    def test_dates(self):
        index = self.make(self.base)
        self.assertEqual(len(index.items), 4)
        self.assertEqual(index.locate(self.q, self.early).row, 0)
        self.assertEqual(index.locate(self.q, self.now).row, 1)
        self.assertEqual(index.locate(self.q, self.later).row, 4)
        self.assertEqual(index.ask(Reader(), self.q, self.now).answer, "orange")

    def test_tie(self):
        index = self.make([*self.base, replace(self.original, stamp=self.now)])
        self.assertIsNone(index.locate(self.q, self.now))

    def test_identity(self):
        self.make(self.base)
        with self.assertRaises(ValueError):
            Relations(self.archive, "0" * 64, self.idx, self.model)
        with self.assertRaises(ValueError):
            Relations(self.archive, self.sha, self.idx[:-1], self.model)

    def test_reject_borrowed_digest(self):
        self.make(self.base)
        other = Timeline(Text(), pack(Text(), self.base[:-1]))
        with self.assertRaises(ValueError):
            Relations(other, self.sha, self.idx, self.model)
        with self.assertRaises(ValueError):
            build(other, self.sha, self.model)

    def test_optional_handles(self):
        for body, name in [
            ("I play chess with sage.", "sage"),
            ("I follow lucid for chess games.", "lucid"),
            ("My current chess coach is river.", "river"),
        ]:
            es = [self.original, replace(self.new, body=body)]
            self.make(es)
            data = build(self.archive, self.sha, self.model, lowercase=True)
            idx = Relations(self.archive, self.sha, data, self.model)
            found = idx.locate(self.q, self.now)
            self.assertEqual(found.row, 1)
            self.assertEqual(body[found.start : found.end], name)

    def test_mask(self):
        self.assertEqual(
            masked(self.original.body, 20, 24), "My chess teacher is someone."
        )

    def test_empty(self):
        index = self.make([Entry(self.now, "assistant", "My teacher is June.")])
        self.assertIsNone(index.locate(self.q, self.now))
