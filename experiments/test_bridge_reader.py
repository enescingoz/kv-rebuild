"""Check dates, provenance, perturbations and the independent scoring rules."""

import json
import unittest
from dataclasses import replace

from bridge_reader import Answer, Entry, Link, answer, latest, scoped, value
from bridge_trial import CASES, NEGATIVE, NOW, POSITIVE, evaluate, prepare
from span_reader import Span


def quote(index, entries, word):
    start = entries[index].body.index(word)
    return Link(index, start, start + len(word))


def oracle(case, v):
    if v in NEGATIVE:
        return None
    order, entries, _ = prepare(case, 0, v)
    a, b = (0, 2) if v == "swap_time" else (1, 3)
    entity = case["old" if a == 0 else "new"]
    text = case["before" if v in ("swap_time", "swap_property") else "after"]
    return Answer(
        text,
        (quote(order.index(a), entries, entity), quote(order.index(b), entries, text)),
    )


class Dummy:
    def spans(self, q, texts):
        return [
            Span(i, body.index("red"), body.index("red") + 3, 1.0)
            for i, body in enumerate(texts)
            if "red" in body
        ]


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(CASES.read_bytes())[0]

    def test_filter(self):
        e = Entry(NOW, "user", "My group is Wren.")
        messages = [
            e,
            replace(e, role="assistant"),
            replace(e, stamp="2024/03/12 (Tue) 14:01"),
        ]
        self.assertEqual(scoped(messages, NOW), [0])
        with self.assertRaises(ValueError):
            scoped([replace(e, role="system")], NOW)
        with self.assertRaises(ValueError):
            value(messages, Link(0, 0, 50))

    def test_missing_current(self):
        e = Entry(NOW, "user", "My current team is Garnet.")
        records = [
            e,
            Entry("2024/03/01 (Fri) 14:00", "user", "My team is Wren."),
            replace(e, body="Wren wears red."),
        ]
        self.assertIsNone(
            answer(Dummy(), records, "What color does my team wear?", NOW)
        )

    def test_tie(self):
        e = Entry(NOW, "user", "My group is Wren.")
        records = [e, replace(e, body="My group is Jade.")]
        self.assertIsNone(latest(records, [Link(0, 12, 16), Link(1, 12, 16)]))

    def test_citation_check(self):
        rows = {v: oracle(self.case, v) for v in POSITIVE + NEGATIVE}

        def score():
            return evaluate([self.case], {"join": [rows]})["join"]

        self.assertEqual(score()["families"], 1)
        r = rows["order"]
        rows["order"] = replace(r, support=r.support[1:])
        self.assertEqual(score()["families"], 0)
        self.assertEqual(score()["positive"]["exact"], 5)
        self.assertEqual(score()["positive"]["both_sources_exact"], 4)
        original = rows["original"]
        rows["future_only"] = original
        with self.assertRaisesRegex(ValueError, "Unauthorized"):
            score()

    def test_controls(self):
        for c in json.loads(CASES.read_bytes()):
            for v in POSITIVE:
                self.assertIsNotNone(oracle(c, v))
            a, b, q = prepare(c, 0, "original")
            d, e, q2 = prepare(c, 0, "order")
            self.assertEqual((a, b, q), (d[::-1], e[::-1], q2))
