"""Causal isolation and fallback checks for a shared prompt and candidate scan."""

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx

from dense_reference import fingerprint
from experiment import encode
from joint_prompt import JointReader, prompt_paths
from kv_rebuild import Session


class Paths(unittest.TestCase):
    def test_separate_first_tokens_and_descendants(self):
        prompt = (-1, [1, 2, 3])
        nodes = [prompt, (0, [4]), (0, [5]), (2, [4]), (1, [6]), (3, [7])]
        self.assertEqual(
            prompt_paths(nodes, set()), [[0], [1], [1, 2], [0, 3], [1, 2, 4]]
        )
        self.assertEqual(prompt_paths([prompt], set()), [])
        for bad in (
            [],
            [(0, [7])],
            [(-1, [])],
            [prompt, (1, [8])],
            [prompt, (0, [5, 6])],
            [prompt, (0, [6]), (0, [6])],
            [prompt, (0, [9])],
            [prompt, *[(i, [5]) for i in range(33)]],
        ):
            with self.assertRaises(ValueError):
                prompt_paths(bad, {9})


@unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Needs local Qwen")
class VerifyJoint(unittest.TestCase):
    def test_wrong_first_guess_true_sibling_and_partial_fallback(self):
        with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(2) as pool:
            store = Session(mode="stock")
            store.ingest_ids(
                encode(store.tok, "The train leaves from platform seven. " * 900)[:4131]
            )
            store.save_session(Path(temp) / "kv")
            prompt = encode(
                store.tok,
                "Which platform is the train leaving from? The train leaves from",
            )
            cache = store.start(prompt, 7)
            expected = []
            hashes = []
            for _ in range(7):
                logits = store.forward(cache, prompt if not expected else expected[-1:])
                expected.append(mx.argmax(logits).item())
                hashes.append(fingerprint(logits))
            engine = JointReader(store.archive, pool, store.ids, rank_rows=32768)
            self.assertEqual(engine.pilot["kv_bytes_read"], len(store.ids) * 28672)
            other = next(i for i in range(12) if i not in expected)
            # This fixture deliberately places the correct path on a sibling
            # after a false subtree, then checks the verifier's own correction.
            nodes = [
                (-1, prompt),
                (0, [other]),
                (1, [expected[1]]),
                (0, [expected[0]]),
                (3, [expected[1]]),
                (4, [other]),
            ]
            batches = []
            with patch("joint_prompt.proposals", return_value=nodes):
                case = engine.generate(prompt, 7, 5, 2, 0.1, on_tokens=batches.append)
            self.assertEqual(case["initial"]["chosen"], 4)
            self.assertEqual(case["initial"]["released"], 3)
            self.assertEqual(batches[0], tuple(expected[:3]))
            self.assertEqual([t for batch in batches for t in batch], expected)
            self.assertEqual([r["logits_sha256"] for r in case["scores"]], hashes)
            self.assertAlmostEqual(
                case["decode_tps"], 4 / (case["total_s"] - case["first_s"])
            )
            self.assertEqual(
                case["kv_bytes_read"],
                len(store.ids) * (28 + 27 * len(case["rounds"])) * 1024,
            )
            with patch("joint_prompt.proposals", return_value=nodes[:3]):
                case = engine.generate(prompt, 7, width=5)
            self.assertEqual(case["initial"]["chosen"], 0)
            self.assertEqual(case["initial"]["released"], 1)
            self.assertEqual([r["logits_sha256"] for r in case["scores"]], hashes)

            def reject(_):
                with self.assertRaises(RuntimeError):
                    engine.generate(prompt, 1)
                raise ValueError("caller cancelled")

            with self.assertRaisesRegex(ValueError, "caller cancelled"):
                engine.generate(prompt, 1, on_tokens=reject)
            single = engine.generate(prompt, 1)
            self.assertEqual(single["scores"][0]["logits_sha256"], hashes[0])
            self.assertEqual(single["rounds"], [])
            self.assertIsNone(single["decode_tps"])
            whole = engine.generate(prompt, 7, width=8, stop_ids={expected[0]})
            self.assertEqual(whole["scores"], single["scores"])
            self.assertEqual(whole["rounds"], [])
