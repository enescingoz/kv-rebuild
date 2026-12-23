"""Weight-free checks of reference coverage, exact grading, and archive recovery."""

import json
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

import direct_seek as direct
from cone import Tape
from native import State


class DirectSeekTests(unittest.TestCase):
    def test_verification_checks_length_and_order(self):
        tape = Tape.build([[0, 1, 2, 3]])
        digest = sha256(np.arange(4, dtype="<u4").tobytes()).hexdigest()
        self.assertEqual(direct.verify(tape, [[0], [1, 2, 3]]), digest)
        for wrong in [[0, 1, 2], [0, 2, 1, 3]]:
            with self.assertRaises(ValueError):
                direct.verify(tape, [wrong])

    def test_first_id_survives_worker_memory_report(self):
        # Run the real subprocess/time wrapper with a tiny stand-in for inference.
        with tempfile.TemporaryDirectory() as temp:
            worker = Path(temp) / "worker.py"
            output = {
                "first": {},
                "checks": [
                    {
                        "reference_first_id": 123,
                        "kv_unequal": 0,
                        "hidden_unequal": 0,
                        "logits_unequal": 0,
                        "greedy_unequal": 0,
                    }
                ],
            }
            worker.write_text(
                f"print(123, flush=True)\nprint({json.dumps(output)!r})\n"
            )
            args = SimpleNamespace(
                model=Path("dummy"), tokens=64, steps=1, sequential=64, sample=1
            )
            with (
                patch("builtins.print"),
                patch.object(direct, "__file__", str(worker)),
                patch.object(direct, "Tokenizer"),
                patch.object(direct, "source", return_value=[np.arange(64)]),
            ):
                result = direct.run(args, Path(temp) / "tokens")
            self.assertTrue(result["passed"])
            self.assertEqual(result["first"]["id"], 123)
            if sys.platform == "darwin":
                self.assertGreater(result["worker_peak_footprint_bytes"], 0)

    def test_reference_boundaries_and_reuse_of_first_seek(self):
        tape = Tape.build([np.arange(65536)])
        with (
            patch.object(direct, "seek") as seek,
            patch.object(direct, "step", return_value=(None, None)) as step,
            patch.object(direct, "carry", return_value=None),
            patch.object(direct, "compare", side_effect=lambda *args: args),
        ):
            for n in [8192, 65536]:
                with self.subTest(n=n):
                    step.reset_mock()
                    seek.reset_mock()
                    final = object()
                    rows = list(direct.checks(None, tape, final, n, 1))
                    self.assertIs(rows[-1][3], final)
                    self.assertEqual(rows[-1][2], 1023)
                    self.assertEqual(seek.call_count, len(rows) - 1)
                    self.assertEqual(
                        [r[2] for r in rows[:3]],
                        [n // 256 - 1, n // 128 - 1, n // 64 - 1],
                    )
                    self.assertEqual([r[5] for r in rows[:3]], ["sequential"] * 3)
                    suffixes = 0 if n == 65536 else 3
                    self.assertEqual(
                        [r[5] for r in rows[3:]], ["opening_plus_suffix"] * suffixes
                    )
                    self.assertEqual(step.call_count, n // 64 + suffixes * 58)

    def test_equal_predicted_ids_do_not_imply_equal_bf16_bits(self):
        # Signed zero differs in the non-winning logit. The control picks a different token.
        model = SimpleNamespace(embed_tokens=SimpleNamespace(as_linear=lambda h: h))
        state = State(size=64)

        def result(values):
            return mx.array([[values]], dtype=mx.bfloat16), state

        tape = Tape.build([np.arange(64)])
        with patch.object(direct, "step", return_value=result([1, 0])):
            row = direct.compare(
                model, tape, 0, result([-0.0, 1]), result([0.0, 1]), "sequential", 1
            )
        self.assertEqual(row["hidden_unequal"], 1)
        self.assertEqual(row["logits_unequal"], 1)
        self.assertEqual(row["greedy_unequal"], 0)
        self.assertEqual(row["control_greedy_unequal"], 1)
