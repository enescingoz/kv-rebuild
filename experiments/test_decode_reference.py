"""Freeze the 2M reference independently of any draft selection or timing."""

import json
import unittest
from hashlib import sha256
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"


class Reference(unittest.TestCase):
    def test_full_width(self):
        n = 2097152
        data = (RUNS / f"dynamic/reference-{n}.json").read_bytes()
        self.assertEqual(
            sha256(data).hexdigest(),
            "66ae5dff38e77e6229cc20e373c17769c78e2f175d8fbe176cc1bb48280a9312",
        )
        ref = json.loads(data)
        build = (RUNS / f"research/seg-{n}.json").read_bytes()
        self.assertEqual(ref["build_sha256"], sha256(build).hexdigest())
        source = json.loads(build)
        self.assertEqual(ref["method"], "stock_two_head")
        self.assertEqual(ref["identity"]["tokens"], n)
        for key in ("manifest_sha256", "identity", "packed_bytes"):
            self.assertEqual(ref[key], source[key])
        self.assertEqual(ref["prompt_tokens"], 19)
        self.assertEqual(ref["packed_read"], 32 * ref["packed_bytes"])
        self.assertEqual(ref["decoded_bytes"], 32 * 28672 * n)
        self.assertEqual(len(ref["scores"]), 32)
        self.assertEqual(len(ref["elapsed_s"]), 32)
        previous = 0
        for i, (t, score) in enumerate(
            zip(ref["elapsed_s"], ref["scores"], strict=True)
        ):
            self.assertGreater(t, previous)
            previous = t
            self.assertEqual(
                score["hidden_elements"], 1536 * (ref["prompt_tokens"] if i == 0 else 1)
            )
            self.assertEqual(score["logits_elements"], 151936)
            self.assertTrue(0 <= score["token"] < 151936)
            for key in ("logits_sha256", "hidden_sha256"):
                self.assertRegex(score[key], r"^[0-9a-f]{64}$")
