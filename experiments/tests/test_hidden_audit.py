"""Audit sampled GPU runs and reject silent corruption, even away from boundaries."""

import io
import json
import unittest
from hashlib import sha256
from pathlib import Path

from attention_markers import WIDTHS, markers
from dense_reference import BLOCK, digest
from hidden_audit import ROW_BYTES, check_rows, plan

HERE = Path(__file__).resolve().parents[1]
RUNS = HERE.parent / "runs" / "research"


def load(key):
    return json.loads((RUNS / (key + ".json")).read_bytes())


class AuditTests(unittest.TestCase):
    def test_nonfinal_block_corruption(self):
        data = bytearray(2 * BLOCK * ROW_BYTES)
        h = sha256(data).hexdigest()
        check_rows(io.BytesIO(data), 0, 2 * BLOCK, h)
        data[13 * ROW_BYTES + 7] = 1
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check_rows(io.BytesIO(data), 0, 2 * BLOCK, h)
        with self.assertRaisesRegex(ValueError, "Truncated"):
            check_rows(io.BytesIO(data[:-1]), 0, 2 * BLOCK, h)

    def test_budget_checkpoints_and_reference(self):
        build = load("budget-check")
        self.assertEqual(
            build["manifest_sha256"], load("segment-smoke")["manifest_sha256"]
        )
        original = load("audit-2048")
        for name, file, offset in (
            ("budget-ref", "final-rows-small", 0),
            ("budget-anchored", "final-rows-anchor", 1024),
        ):
            ref = load(name)
            self.assertTrue(ref["passed"])
            for key in ("branches", "layer_sha256", "last"):
                self.assertEqual(ref[key], original[key])
            for k, source in (
                ("probe_sha256", "budget-probe"),
                ("build_sha256", "budget-check"),
            ):
                self.assertEqual(ref[k], digest(RUNS / (source + ".json")))
            report = load(file)
            self.assertEqual(
                report["sha256"]["reference"], digest(RUNS / (name + ".json"))
            )
            self.assertEqual(report["sha256"]["checkpoint"], ref["hidden_file_sha256"])
            self.assertEqual(
                report["sha256"]["script"], digest(HERE / "hidden_audit.py")
            )
            rows, blocks = plan(build, load("segment-reference"), offset, True)
            self.assertEqual(
                [list(pair[:2]) for pair in rows], report["raw_final_ranges"]
            )
            self.assertEqual(sorted(blocks), report["normalized_block_ends"])
            self.assertEqual(report["raw_final_rows"], 2048 - offset)
            self.assertEqual(report["branch_rows_excluded"], 43)
            self.assertEqual(report["logits"], len(blocks) * 151936)
        del build["segments"][0]["layers"][-1]["hidden_sha256"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            plan(build, load("segment-reference"), 0, True)
        plan(build, load("segment-reference"), 1024, True)

    def test_older_run_reports_only_measured_blocks(self):
        native = load("../overnight/native-reference")
        build = load("seg-262144")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            plan(build, native, 0, True)
        rows, blocks = plan(build, native, 0, False)
        report = load("final-rows-262144")
        self.assertEqual(rows, [])
        self.assertEqual(report["raw_final_rows"], 0)
        self.assertEqual(sorted(blocks), [*range(512, 131073, 512), 262144])
        self.assertEqual(report["normalized_block_ends"], sorted(blocks))
        self.assertEqual(report["normalized_values"], len(blocks) * 512 * 1536)
        self.assertEqual(report["logits"], len(blocks) * 151936)
        for key, source in (
            ("reference", "audit-262144"),
            ("build", "seg-262144"),
            ("native", "../overnight/native-reference"),
        ):
            self.assertEqual(report["sha256"][key], digest(RUNS / (source + ".json")))
        self.assertEqual(report["sha256"]["script"], digest(HERE / "hidden_audit.py"))

    def test_known_outputs_both_widths(self):
        for n in (2048, 4194304):
            report = load(f"mix-{n}")
            self.assertEqual(report["script"], digest(HERE / "attention_markers.py"))
            self.assertEqual(report["tokens"], n)
            self.assertEqual(report["cache_bytes"], (n + 512) * 2 * 2 * 128 * 2)
            self.assertTrue(report["passed"])
            self.assertEqual(report["control"]["unequal"], {"mask_disabled": 24})
            plans = [(w, i) for w in WIDTHS for i in range(3 if w in (1, 6) else 2)]
            for (w, i), case in zip(plans, report["cases"], strict=True):
                self.assertEqual((case["width"], case["phase"]), (w, i))
                self.assertEqual(case["positions"], markers(n, w, i))
                self.assertEqual(case["unequal"], {"wide": 0, "split": 0})
                self.assertEqual(case["values_per_path"], 12 * w * 128)
                self.assertEqual(
                    case["nonzero_per_path"], 12 * w * (128 if i == 2 else 1)
                )
            self.assertEqual(
                sum(c["values_per_path"] for c in report["cases"]), 1694208
            )
            self.assertEqual(sum(c["nonzero_per_path"] for c in report["cases"]), 23904)

    def test_two_attention_tiles(self):
        for n in (2048, 786432):
            row = load("paired-attn-" + str(n))
            self.assertEqual(row["script"], digest(HERE / "paired_attention.py"))
            self.assertEqual(row["prefix"], n)
            self.assertEqual(row["values_per_call"], 2 * 512 * 6 * 128)
            self.assertEqual(
                (row["changed_first"], row["changed_second"], row["control_mismatch"]),
                (0, 512 * 6 * 128, 0),
            )
            self.assertEqual(
                [item["paired"] for item in row["measurements"]],
                [False, True, True, False] * 3,
            )
            self.assertFalse(
                any(
                    item["mismatches"] for item in [row["warmup"], *row["measurements"]]
                )
            )
