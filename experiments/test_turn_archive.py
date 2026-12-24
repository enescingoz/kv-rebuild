"""Date-safe keyword search and verified token citations across page boundaries."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

from bridge_reader import Entry
from chain_search import labels, seek
from cone import PAGE
from span_reader import Span
from turn_archive import Timeline, pack


class Text:
    def to_str(self):
        return "test codec"

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(
            ids=list(map(ord, text)), offsets=[(i, i + 1) for i in range(len(text))]
        )

    def encode_batch(self, texts, add_special_tokens=False):
        return [self.encode(t) for t in texts]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(map(chr, ids))


class Reader:
    def spans(self, q, messages):
        return [
            Span(j, r.index("orange"), r.index("orange") + 6, 1.0)
            for j, r in enumerate(messages)
            if "orange" in r
        ]


class TurnArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tok = Text()
        self.now = "2024/02/13 (Tue) 12:00"
        self.old = Entry("2024/02/09 (Fri) 12:00", "user", "My chess teacher is Nova.")
        self.new = Entry("2024/02/11 (Sun) 12:00", "user", "My chess teacher is Iris.")
        self.fact = Entry(self.now, "user", "Iris wears orange.")
        self.entries = [self.new, self.old, self.fact]
        self.q = "Which color does my chess teacher wear?"

    def archive(self, entries):
        return Timeline(self.tok, pack(self.tok, entries))

    def test_earlier_cutoff(self):
        a = self.archive(self.entries)
        self.assertEqual(a.search("orange", self.new.stamp), [])
        self.assertEqual(a.search("orange", self.now)[0][0], 2)
        with self.assertRaises(ValueError):
            a.entry(2, self.new.stamp)
        with self.assertRaises(ValueError):
            a.cite(-1, self.now, 1, 2)

    def test_role_isolation(self):
        es = [self.old, self.new, replace(self.fact, role="assistant")]
        a = self.archive(es)
        self.assertEqual(
            a.search("Iris", self.now), self.archive(es[:2]).search("Iris", self.now)
        )
        with self.assertRaises(ValueError):
            a.entry(2, self.now)
        self.assertFalse(seek(a, Reader(), self.q, self.now).answer)

    def test_sources(self):
        a = self.archive(self.entries)
        self.assertEqual(seek(a, Reader(), self.q, self.now).answer, "orange")
        x = seek(a, Reader(), self.q, self.now)
        self.assertEqual([q.row for q in x.citations], [0, 2])
        self.assertEqual([q.text for q in x.citations], ["Iris", "orange"])
        self.assertEqual(a.sizes["archive"] * 2, sum(a.sizes.values()))

    def test_withdrawal(self):
        a = self.archive(
            [*self.entries, Entry(self.now, "user", "I no longer work with Iris.")]
        )
        self.assertFalse(seek(a, Reader(), self.q, self.now).answer)

    def test_changes(self):
        x = pack(self.tok, self.entries)
        with self.assertRaises(ValueError):
            Timeline(self.tok, x[:-1])
        self.tok.to_str = lambda: "other"
        with self.assertRaises(ValueError):
            Timeline(self.tok, x)

    def test_page_boundary(self):
        a = self.archive(
            [
                replace(self.old, body="x " * (PAGE // 2 - 2)),
                replace(self.new, body="Montre\u0301al in May"),
            ]
        )
        self.assertEqual(a.entry(1, self.now).body, "Montréal in May")
        self.assertEqual(a.cite(1, self.now, 0, 8).tokens, (PAGE - 4, PAGE + 4))

    def test_lowercase_update(self):
        for s, name in (
            ("My opponent plays as kiwi.", "kiwi"),
            ("My new cat is named dot.", "dot"),
            ("I work with Sam Lee.", "Sam Lee"),
        ):
            self.assertEqual([s[i:j] for i, j, _ in labels(s)], [name])
