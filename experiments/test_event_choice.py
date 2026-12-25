"""Synthetic time shifts, ambiguous evidence, release dates and order checks."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import mlx.core as mx

from event_choice import branches, choose, labels, resolve
from operands import Turn
from quantity_plan import Task
from test_evidence_probe import FakeEntry, FakeModel, FakeTokenizer

NOW = "2025/04/12 (Sat) 11:00"


def choices(a, b=None, *, missing=False):
    return {
        "first": [{"index": x} for x in a],
        "reverse": [{"index": x} for x in (a if b is None else b)],
        "checks": [{"margins": [1, 2 if missing else -1]} for _ in a],
    }


class EventChoiceTests(unittest.TestCase):
    def task(self, day=3, extra="I visited the museum on April 1."):
        rows = [
            Turn(j, 0, NOW, "user", text)
            for j, text in enumerate(
                (
                    f"I mailed my application on April {day}.",
                    "I received my permit on April 11.",
                    extra,
                )
            )
        ]
        rows.append(
            Turn(
                3,
                0,
                "2025/04/13 (Sun) 10:00",
                "user",
                "I mailed my application on April 8.",
            )
        )
        return Task.select(
            rows,
            "How many days between the day I mailed my application and the day I received my permit?",
            NOW,
        )

    def test_recompute_from_quoted_dates(self):
        for day in (3, 6):
            task = self.task(day)
            self.assertEqual([r.session for r in task.rows], [0, 1])
            result = resolve(task, choices([0, 1]), "agree_contrast")
            self.assertEqual(result.answer, str(11 - day))
            self.assertEqual(result.sources, task.rows)
            self.assertEqual(result.operands[0], f"2025-04-0{day}")
            alternative = replace(
                task,
                question="How many days passed between when I filed the papers and when I got the permit?",
            )
            self.assertEqual(resolve(alternative, choices([0, 1]), "first"), result)
            broken = replace(
                task, rows=(replace(task.rows[0], day=task.rows[1].day), task.rows[1])
            )
            self.assertFalse(resolve(broken, choices([0, 1]), "first").answer)

    def test_disagreement_and_missing_evidence(self):
        task = self.task()
        p = choices([0, 1], [1, 0])
        self.assertFalse(resolve(task, p, "agree").answer)
        self.assertTrue(resolve(task, p, "first").answer)
        for pred in (
            choices([0, None]),
            choices([1, 1]),
            choices([0, 1], missing=True),
        ):
            self.assertFalse(resolve(task, pred, "agree_contrast").answer)
        with self.assertRaises(ValueError):
            resolve(task, choices([0, -1]), "first")
        with self.assertRaises(ValueError):
            resolve(task, choices([0, 1], [0]), "first")

    def test_forced_logits_never_contain_previous_branch(self):
        model = FakeModel()
        with (
            mx.stream(mx.cpu),
            patch(
                "mlx_lm.models.cache.make_prompt_cache",
                return_value=[FakeEntry(), FakeEntry()],
            ),
        ):
            results = branches(model, [[8, 9, 5], [8, 9, 6]], [0, 1])
        self.assertEqual(model.calls, [[8, 9], [8, 9, 5], [8, 9, 6]])
        self.assertEqual([int(r[0].argmax()) for r in results], [0, 1])
        with self.assertRaises(ValueError):
            labels(FakeTokenizer(), "ABX")

    def test_reverse_order_maps_back_to_original_id(self):
        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return [1, 2]

            def encode(self, text, **kwargs):
                return [ord(text)]

        import numpy as np

        with patch(
            "event_choice.branches",
            return_value=[
                (np.array([3.0, 2.0, 1.0]), False),
                (np.array([1.0, 2.0, 2.0]), False),
            ],
        ):
            out = choose((None, Tokenizer()), self.task(), ["event1", "event2"], [1, 0])
        self.assertEqual([v["index"] for v in out], [1, None])
        self.assertTrue(out[1]["tied"])
