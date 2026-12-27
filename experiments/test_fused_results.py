"""Audit saved causal decode results on a CPU without opening the model."""

import hashlib
import json
import unittest
from pathlib import Path


class FusedTables(unittest.TestCase):
    def test_match_stock_and_account_for_proposals(self):
        root = Path(__file__).resolve().parents[1] / "runs"
        for n, layers, questions, expected, peak in (
            (65536, 28, 80, 26.69, 4.81),
            (130560, 20, 128, 21.61, 6.79),
        ):
            with self.subTest(n=n):
                source = (root / f"reader/parity-stock-{n}.json").read_bytes()
                stock = json.loads(source)
                result = json.loads((root / f"dynamic/fused-{n}.json").read_bytes())
                self.assertEqual(
                    result["reference_sha256"], hashlib.sha256(source).hexdigest()
                )
                self.assertEqual(stock["mode"], "stock")
                self.assertEqual(result["mode"], "fused_resident")
                self.assertEqual(result["tokens"], n)
                for key in (
                    "tokens",
                    "manifest_sha256",
                    "input_sha256",
                    "ids",
                    "logits",
                    "answers",
                ):
                    self.assertEqual(stock[key], result[key])
                self.assertEqual(len(result["ids"]), 256)
                self.assertEqual(len(result["logits"]), 256)
                self.assertEqual(len(result["answers"]), questions)
                self.assertEqual(result["packed_layers"], layers)
                self.assertEqual(result["depth"], 5)
                self.assertLess(result["resident_kv_bytes"], n * 28672)
                self.assertEqual(result["post_setup_kv_reads"], 0)
                self.assertGreater(result["setup_s"], 0)
                self.assertLessEqual(result["peak_decode"], result["peak_bytes"])
                self.assertEqual(round(result["peak_bytes"] / 1e9, 2), peak)
                self.assertEqual(round(result["decode_tps"], 2), expected)
                self.assertAlmostEqual(
                    result["decode_tps"], 255 / (result["seconds"] - result["first_s"])
                )
                self.assertEqual(len(result["rounds"]), 129 if n == 65536 else 90)
                last = result["first_s"]
                released = 1
                for proposed, count, t in result["rounds"]:
                    self.assertLess(last, t)
                    self.assertTrue(0 <= proposed <= min(5, 255 - released))
                    self.assertTrue(1 <= count <= proposed + 1)
                    released += count
                    last = t
                self.assertEqual(released, 256)
                self.assertLessEqual(last, result["seconds"])
                repeats = json.loads(
                    (root / f"dynamic/fused-repeat-{n}.json").read_bytes()
                )
                self.assertEqual(repeats["tokens"], n)
                self.assertEqual(repeats["packed_layers"], layers)
                self.assertEqual(
                    sorted(row["depth"] for row in repeats["trials"]), [0, 0, 5, 5]
                )
                expected_hash = hashlib.sha256(
                    json.dumps(
                        [stock["ids"], stock["logits"]], separators=(",", ":")
                    ).encode()
                ).hexdigest()
                for row in repeats["trials"]:
                    self.assertEqual(row["verified_ids"], 256)
                    self.assertEqual(row["result_sha256"], expected_hash)
                    self.assertEqual(
                        row["rounds"], len(result["rounds"]) if row["depth"] else 255
                    )
                    self.assertTrue(
                        0 < row["p95_gap_s"] <= row["longest_gap_s"] < row["seconds"]
                    )
                    self.assertAlmostEqual(
                        row["decode_tps"], 255 / (row["seconds"] - row["first_s"])
                    )
