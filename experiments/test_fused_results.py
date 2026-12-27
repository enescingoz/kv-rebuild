"""Audit saved causal decode results on a CPU without opening the model."""

import hashlib
import json
import unittest
from itertools import pairwise
from pathlib import Path
from statistics import median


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

    def test_same_four_prompts_inside_configured_window(self):
        root = Path(__file__).resolve().parents[1] / "runs"
        prompts = json.loads((root / "dynamic/extended-2097152.json").read_bytes())[
            "cases"
        ]
        for n, layers in ((65536, 0), (130560, 9)):
            with self.subTest(n=n):
                control = (root / f"dynamic/within-stock-{n}.json").read_bytes()
                source = (root / f"reader/parity-stock-{n}.json").read_bytes()
                ref = json.loads(control)
                baseline = json.loads(source)
                trial = json.loads(
                    (root / f"dynamic/within-paired-{n}.json").read_bytes()
                )
                self.assertEqual(
                    trial["reference_sha256"], hashlib.sha256(control).hexdigest()
                )
                self.assertEqual(
                    ref["anchor_sha256"], hashlib.sha256(source).hexdigest()
                )
                self.assertEqual(ref["manifest_sha256"], baseline["manifest_sha256"])
                self.assertEqual(ref["mode"], "stock")
                self.assertEqual(trial["mode"], "paired_fused_decode")
                self.assertEqual(trial["packed_layers"], layers)
                self.assertEqual(trial["post_setup_kv_reads"], 0)
                self.assertEqual(trial["resident_kv_bytes"] == n * 28672, layers == 0)
                self.assertTrue(0 < trial["resident_kv_bytes"] <= n * 28672)
                self.assertTrue(0 < trial["peak_bytes"] < 7_000_000_000)
                for report in (ref, trial):
                    self.assertEqual(report["tokens"], n)
                    self.assertEqual(report["steps"], 64)
                    self.assertGreater(report["setup_s"], 0)
                    for case in report["cases"]:
                        self.assertGreater(case["first_s"], 0)
                        self.assertAlmostEqual(
                            case["decode_tps"], 63 / (case["seconds"] - case["first_s"])
                        )
                for key in ("ids", "logits"):
                    self.assertEqual(ref["cases"][0][key], baseline[key][:64])
                self.assertEqual(len(trial["cases"]), 8)
                for i, (r, original) in enumerate(
                    zip(ref["cases"], prompts, strict=True)
                ):
                    self.assertEqual(r["prompt"], i)
                    self.assertEqual(len(r["ids"]), 64)
                    self.assertEqual(len(r["logits"]), 64)
                    for value in r["logits"]:
                        self.assertEqual(len(bytes.fromhex(value)), 32)
                    signature = json.dumps(
                        [r["ids"], r["logits"]], separators=(",", ":")
                    ).encode()
                    for j, t in enumerate(trial["cases"][2 * i : 2 * i + 2]):
                        adaptive = ((i + j) % 2 == 0) == (n == 65536)
                        self.assertEqual(t["adaptive"], adaptive)
                        self.assertEqual(t["depth"], 12 if adaptive else 5)
                        self.assertEqual(t["prompt"], i)
                        for key in ("prompt_tokens", "prompt_sha256"):
                            self.assertEqual(r[key], original[key])
                            self.assertEqual(t[key], r[key])
                        self.assertEqual(
                            t["result_sha256"], hashlib.sha256(signature).hexdigest()
                        )
                        released = 1
                        last = t["first_s"]
                        for proposed, count, time in t["rounds"]:
                            self.assertTrue(last < time <= t["seconds"])
                            self.assertTrue(
                                0 <= proposed <= min(t["depth"], 63 - released)
                            )
                            self.assertTrue(1 <= count <= proposed + 1)
                            released += count
                            last = time
                        self.assertEqual(released, 64)
                active = [r for r in trial["cases"] if r["adaptive"]]
                copies = [r for r in trial["cases"] if not r["adaptive"]]
                rates = [
                    round(median(c["decode_tps"] for c in rows[1:]), 2)
                    for rows in (ref["cases"], copies, active)
                ]
                peaks = [round(d["peak_bytes"] / 1e9, 2) for d in (ref, trial)]
                gaps = [
                    round(
                        max(
                            b - a
                            for c in rows
                            for a, b in pairwise(
                                [c["first_s"]] + [r[2] for r in c["rounds"]]
                            )
                        ),
                        2,
                    )
                    for rows in (copies, active)
                ]
                expected = (
                    ([16.49, 17.11, 19.90], [5.55, 5.25], [0.22, 0.70])
                    if n == 65536
                    else ([10.83, 8.78, 12.78], [7.54, 6.92], [0.33, 0.48])
                )
                self.assertEqual((rates, peaks, gaps), expected)
