"""Guard the current-assignment reader against stale answers and invented quotes."""

import json
import unittest
from dataclasses import replace

from bridge_reader import Entry, value
from bridge_trial import NEGATIVE, NOW, POSITIVE, prepare
from current_link import binding, resolve, scope, tidy
from link_trial import FRESH, controls
from span_reader import Span


class Probe:
    def __init__(self):
        self.texts = []

    def spans(self, q, bodies):
        self.texts.extend(bodies)
        return [
            Span(i, b.index("orange"), b.index("orange") + 6, 7.0)
            for i, b in enumerate(bodies)
            if "orange" in b
        ]


class CurrentLinkTest(unittest.TestCase):
    def setUp(self):
        self.model = Probe()
        self.question = "What colour does my current chess team wear?"
        self.old = Entry(
            "2024/03/01 (Fri) 14:00", "user", "My current chess team is Avon."
        )
        self.new = Entry("2024/03/02 (Sat) 14:00", "user", "I play chess with Pyke.")
        self.detail = Entry("2024/03/03 (Sun) 14:00", "user", "Pyke wears orange.")
        self.entries = [
            self.detail,
            self.old,
            self.new,
            replace(self.detail, body="Avon wears blue."),
        ]

    def ask(self, entries):
        return resolve(self.model, entries, self.question, NOW)

    def test_dated(self):
        for entries in (self.entries, self.entries[::-1]):
            x = self.ask(entries)
            self.assertEqual([value(entries, k) for k in x.support], ["Pyke", "orange"])
        self.assertIsNone(self.ask(self.entries[1:]))
        self.assertEqual(self.model.texts, [self.detail.body] * 2)

    def test_retracted(self):
        stopped = Entry(NOW, "user", "I no longer play with Pyke.")
        self.assertIsNone(self.ask([*self.entries, stopped]))
        self.assertIsNone(
            self.ask(
                [*self.entries, replace(stopped, body="Pyke stopped wearing orange.")]
            )
        )
        for e in (
            replace(stopped, role="assistant"),
            replace(stopped, stamp="2024/03/12 (Tue) 14:05"),
        ):
            self.assertEqual(self.ask([*self.entries, e]).text, "orange")
        self.assertNotIn(stopped.body, self.model.texts)

    def test_ambiguity(self):
        self.assertIsNone(
            self.ask([self.detail, self.old, replace(self.new, stamp=self.old.stamp)])
        )
        self.assertIsNone(
            self.ask([*self.entries, replace(self.detail, body="Pyke wears black.")])
        )

    def test_quote(self):
        body = "I play chess with “aria_24”."
        es = [replace(self.new, body=body)]
        p = binding(es, scope(es, NOW), self.question)
        self.assertEqual(value(es, p), "aria_24")
        self.assertEqual(tidy("at the beach", 0, 12), (7, 12))
        self.assertEqual(tidy("room seven", 5, 10), (0, 10))

    def test_fixture_consistency(self):
        cases = json.loads(FRESH.read_bytes())
        self.assertEqual(len(cases), 40)
        for i, case in enumerate(cases):
            self.assertEqual(len(list(controls(case, i))), 5)
            for variant in POSITIVE + NEGATIVE:
                order, entries, _ = prepare(case, i, variant)
                if variant in POSITIVE:
                    for j, n in ((0, "old"), (1, "new")):
                        self.assertIn(case[n], entries[order.index(j)].body)
                        self.assertIn(case[n], entries[order.index(j + 2)].body)
