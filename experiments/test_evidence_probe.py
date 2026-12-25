"""Answers and unknowns must be paired, even when a guard abstains more often."""

import unittest
from unittest.mock import patch

import mlx.core as mx

from evidence_probe import answer, split
from probe_pairs import evaluate
from time_check import fingerprint


class FakeModel:
    def __init__(self):
        self.calls = []

    def __call__(self, tokens, cache):
        row = tokens[0].tolist()
        for entry in cache:
            entry.active.extend(row)
        self.calls.append(list(cache[0].active))
        # Distinct binary verdicts, then a one-token response and EOS.
        best = {5: 0, 6: 1, 7: 2, 2: 3}.get(row[-1], 3)
        return mx.array([[[int(i == best) for i in range(4)]]])


class FakeEntry:
    def __init__(self):
        self.active = []

    @property
    def offset(self):
        return len(self.active)

    def trim(self, count):
        del self.active[-count:]


class FakeTokenizer:
    eos_token_ids = (3,)

    def encode(self, text, **kw):
        return [int(text == "No")]

    def decode(self, tokens):
        return "red" if tokens == [2] else "bad"


class EvidenceProbeTests(unittest.TestCase):
    def test_no_first_decision_leakage(self):
        model = FakeModel()
        chats = [[8, 9, i] for i in (5, 6, 7)]
        with (
            mx.stream(mx.cpu),
            patch("evidence_probe.prompts", return_value=chats),
            patch(
                "mlx_lm.models.cache.make_prompt_cache",
                return_value=[FakeEntry(), FakeEntry()],
            ),
        ):
            got = answer((model, FakeTokenizer()), "What colour?", "It was red.")
        self.assertEqual(got["reply"], "red")
        self.assertEqual(got["margins"], [1, -1])
        self.assertEqual(model.calls, [[8, 9], *chats, [8, 9, 7, 2]])
        with self.assertRaises(ValueError):
            split([[1, 2], [1, 2], [1, 2, 3]])

    def test_pair_requires_the_answer(self):
        story = {
            "question": "shade?",
            "contexts": ["red", "no color"],
            "targets": ["red", "crimson"],
        }
        raw = {"reply": "red", "margins": [1, -1], "other": 0, "clipped": False}
        items = [story]
        a, b = [fingerprint([story["question"], s]) for s in story["contexts"]]
        preds = {a: raw, b: dict(raw, margins=[-1, 1])}
        self.assertEqual(evaluate(items, preds, "direct")["passed"], 0)
        self.assertEqual(evaluate(items, preds, "both")["passed"], 1)
        self.assertEqual(
            evaluate(items, {a: preds[b], b: preds[b]}, "both")["lost_correct"], 1
        )
        self.assertEqual(
            evaluate(items, {a: dict(raw, reply="blue"), b: preds[b]}, "both")[
                "passed"
            ],
            0,
        )
        self.assertEqual(
            evaluate(items, {a: raw, b: dict(raw, reply="", clipped=True)}, "direct")[
                "passed"
            ],
            0,
        )
