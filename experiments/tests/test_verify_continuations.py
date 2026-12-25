"""Check that the continuous reference never skips a block or consumes a prediction."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import verify_continuations as check
from cone import Tape
from native import State

COUNTERS = ("hidden_unequal", "kv_unequal", "greedy_unequal", "logits_unequal")


class ContinuousTests(unittest.TestCase):
    def test_contiguous_reference_and_sticky_failure(self):
        pages = 64
        tape = Tape.build([np.arange(pages * 8)])

        def step(model, state, ids):
            self.assertEqual(ids.tolist(), [state.size, state.size + 1])
            return None, State(size=state.size + 2)

        def compare(model, archived, block, actual, reference, kind, steps):
            self.assertIs(archived, tape)
            self.assertEqual(reference[1].size, (block + 1) * 2)
            self.assertEqual(actual, block)
            self.assertEqual(kind, "sequential")
            self.assertEqual(steps, 32)
            return {
                "block": block,
                **{k: int(block == 31 and k == "logits_unequal") for k in COUNTERS},
            }

        progress = []
        with (
            patch.object(check, "PAGE", 8),
            patch.object(check, "STEP", 2),
            patch.object(check, "step", step),
            patch.object(check, "carry", lambda state: state),
            patch.object(check, "seek", lambda model, tape, b: b),
            patch.object(check, "compare", compare),
        ):
            self.assertFalse(check.verify(None, tape, 32, progress.append))
        self.assertEqual(
            [p["tokens_processed"] for p in progress], list(range(8, 513, 8))
        )
        self.assertEqual([p["complete"] for p in progress], [False] * 63 + [True])
        self.assertEqual(
            [p["passed_so_far"] for p in progress], [True] * 7 + [False] * 57
        )
        self.assertEqual(
            [c["block"] for c in progress[-1]["checks"]], [3, 31, 63, 127, 191, 255]
        )
        self.assertEqual(len(progress[0]["checks"]), 1)

    def test_corrupted_carry_aborts_before_progress(self):
        tape = Tape.build([[1, 2]])
        with (
            patch.object(check, "PAGE", 2),
            patch.object(check, "STEP", 2),
            patch.object(check, "step", return_value=(None, None)),
            patch.object(check, "carry"),
            patch.object(check, "state_digest", side_effect=["before", "after"]),
            patch.object(check, "seek"),
            patch.object(check, "compare"),
            self.assertRaisesRegex(ValueError, "altered"),
        ):
            check.verify(None, tape, 1, self.fail)

    def test_partial_page_rejected(self):
        with self.assertRaisesRegex(ValueError, "complete pages"):
            check.verify(None, Tape.build([[0]]), 1, self.fail)


RUNS = Path(__file__).resolve().parents[2] / "runs" / "dev"


@unittest.skipUnless(
    (RUNS / "continuous-full.json").exists(), "Requires complete 4M run"
)
class PublishedReferenceTests(unittest.TestCase):
    def test_suffix_predictions_match_fresh_uninterrupted_reference(self):
        continuous = json.loads((RUNS / "continuous-full.json").read_text())
        direct = json.loads((RUNS / "direct.json").read_text())
        self.assertTrue(
            continuous["complete"] and continuous["passed_so_far"] and direct["passed"]
        )
        self.assertEqual(continuous["storage"]["input_sha256"], direct["input_sha256"])
        self.assertEqual(continuous["identity"]["tape"], direct["tape_sha256"])
        self.assertEqual(continuous["tokens_processed"], 2**22)
        by_length = {c["tokens"]: c for c in continuous["checks"]}
        self.assertEqual(
            list(by_length), [2**16, 2**19, 2**20, 2**21, 3 * 2**20, 2**22]
        )
        for c in continuous["checks"]:
            self.assertEqual(c["reference"], "sequential")
            self.assertEqual(c["greedy_checked"], 32)
            self.assertEqual(c["logits_checked"], 32 * 151936)
            self.assertFalse(any(c[key] for key in COUNTERS))
        suffix = [
            c for c in direct["checks"] if c["reference"] == "opening_plus_suffix"
        ]
        self.assertEqual([c["tokens"] for c in suffix], [2**20, 2**21, 2**22])
        for prior in suffix:
            current = by_length[prior["tokens"]]
            for k in (
                "reference_first_id",
                "greedy_checked",
                "logits_checked",
                "reference_logits_sha256",
            ):
                self.assertEqual(prior[k], current[k])
        self.assertEqual(by_length[2**22]["reference_first_id"], direct["first"]["id"])
