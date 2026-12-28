"""Offline checks for the two-reader speed comparison."""

import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from .history import sha
from .metrics import DiskUsage, device_busy, process_io
from .resident_budget import estimate
from .timing import summarize

ROOT = Path(__file__).resolve().parents[2] / "runs/qwen4"


class TimingTest(TestCase):
    def setUp(self):
        self.source = (ROOT / "131072" / "query.json").read_bytes()
        data = json.loads(self.source)
        self.sample = {
            "prefix": data["prefix"],
            "checkpoint_sha256": data["checkpoint_sha256"],
            "prompts_sha256": sha(self.source),
            "peak_process_bytes": data["peak_process_bytes"],
            "peak_resident_bytes": data["peak_resident_bytes"],
            "peak_mlx_bytes": data["peak_mlx_bytes"],
            "rounds": [
                {
                    "results": data["results"],
                    "device_busy_percent": [42, 38],
                    "disk_read_bytes": 1200000000,
                }
            ],
        }

    def test_decode_excludes_stop_and_first(self):
        (row,) = summarize(self.source, self.sample)
        self.assertEqual(row["steps"], 25)
        self.assertEqual(round(row["decode_tok_s"], 2), 2.36)
        self.assertEqual(round(row["overall_tok_s"], 2), 0.97)
        self.assertEqual(row["device_busy_percent"], 40)

    def test_modified_time_and_prediction_fail(self):
        row = self.sample["rounds"][0]["results"][1]
        row["decode_visible_per_s"] += 1
        with self.assertRaisesRegex(ValueError, "Timing"):
            summarize(self.source, self.sample)
        row["steps"][0]["hidden_sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "Prediction"):
            summarize(self.source, self.sample)

    def test_missing_response_and_bad_source_fail(self):
        self.sample["rounds"][0]["results"].pop()
        with self.assertRaisesRegex(ValueError, "question"):
            summarize(self.source, self.sample)
        with self.assertRaisesRegex(ValueError, "prompt file"):
            summarize(self.source + b" ", self.sample)

    def test_unverified_and_mixed_precision_are_rejected(self):
        self.sample["engine"] = "omlx"
        for fields in (None, ["U32", "F32", "F32"], ["U32", "BF16", "F32"]):
            self.sample["expert_format"] = fields
            with self.assertRaisesRegex(ValueError, "expert precision"):
                summarize(self.source, self.sample, show_differences=True)

    def test_no_credit_after_different_inputs(self):
        steps = self.sample["rounds"][0]["results"][0]["steps"]
        steps[1]["token"] += 1
        (got,) = summarize(self.source, self.sample, show_differences=True)
        self.assertEqual(got["shared_inputs"], 25 - len(steps) + 2)
        self.assertEqual(got["matching_ids"], got["shared_inputs"] - 1)
        self.assertEqual(got["bit_exact"], got["matching_ids"])

    def test_io_counters(self):
        def measure(pid, version, buffer):
            self.assertEqual(version, 4)
            values = buffer._obj.through_logical_writes
            values[16], values[17], values[27] = 42, 17, 188
            return 0

        with patch(process_io.__module__ + "._reader", return_value=measure):
            sample = process_io()
        self.assertEqual(sample, DiskUsage(42, 17, 188))
        self.assertEqual(sample.since(DiskUsage(23, 17, 11)), DiskUsage(19, 0, 177))
        with self.assertRaises(ValueError):
            sample.since(DiskUsage(43, 15, 123))

    def test_gpu_counter_format(self):
        with patch(
            "subprocess.check_output",
            return_value=b'"Renderer Utilization %"=61,"Device Utilization %"=93',
        ) as mock:
            self.assertEqual(device_busy(), 93)
            mock.return_value = b'"Device Utilization %"=101'
            with self.assertRaises(ValueError):
                device_busy()


class SavedComparisonTest(TestCase):
    @staticmethod
    def measured(directory, mode, allow=False):
        sample = json.loads((directory / (mode + ".json")).read_bytes())
        rows = summarize(
            (directory / "query.json").read_bytes(), sample, show_differences=allow
        )
        return sample, rows

    def test_table_uses_the_second_pass(self):
        lines = (ROOT.parents[1] / "docs/qwen4-readers.md").read_text().splitlines()
        for n, count in ((65536, 19), (131072, 25), (262144, 28), (524288, 22)):
            for mode in ("rebuild", "omlx") if n < 524288 else ("rebuild",):
                with self.subTest(n=n, mode=mode):
                    data, pair = self.measured(ROOT / str(n), mode)
                    self.assertEqual(data["workers"], 0 if mode == "omlx" else 4)
                    self.assertEqual(data["engine"], mode)
                    self.assertEqual([row["bit_exact"] for row in pair], [count, count])
                    row = pair[1]
                    title = "oMLX" if mode == "omlx" else "KV Rebuild"
                    self.assertIn(
                        f"| {n:,} | [{title}](../runs/qwen4/{n}/{mode}.json) | {data['peak_process_bytes'] / 1e9:.2f} GB | {data['peak_mlx_bytes'] / 1e9:.2f} GB | {row['first_s']:.2f} s | {row['decode_tok_s']:.2f} tok/s | {row['device_busy_percent']:.0f}% |",
                        lines,
                    )

    def test_chat_resident_budget(self):
        d = ROOT / "524288"
        budget = json.loads((d / "cache/budget.json").read_bytes())
        archive = json.loads((d / "chat/audit.json").read_bytes())["archive"]
        self.assertEqual(budget, estimate(budget["tensor_bytes"]))
        self.assertEqual(budget["prefix"], archive["prefix"])
        self.assertEqual(budget["kv_bytes"], archive["kv_bytes"])
        self.assertEqual(
            budget["index_bytes"], archive["index_bytes"] + archive["pool_bytes"]
        )
        self.assertEqual(budget["position_bytes"], 10 * 524288 * 4)
        self.assertEqual(budget["tensor_bytes"]["recurrent"], 64_536_592)
        self.assertEqual(budget["tensor_bytes"]["mtp"], 510_062_208)
        self.assertEqual(budget["weights_bytes"], 21_521_591_448)
        self.assertEqual(budget["resident_bytes"], 34_022_239_400)
        self.assertEqual(budget["resident_with_ngram_bytes"], 46_822_526_122)

    def test_cache_only_comparison_at_512k(self):
        d = ROOT / "524288"
        source = (d / "query.json").read_bytes()
        lines = (ROOT.parents[1] / "docs/qwen4-readers.md").read_text().splitlines()
        for engine, label in (
            ("full", "All KV in RAM"),
            ("rebuild", "Selected KV from disk"),
        ):
            path = f"cache/{engine}.json"
            sample = json.loads((d / path).read_bytes())
            self.assertEqual(sample["engine"], engine)
            self.assertEqual(sample["workers"], 4)
            self.assertEqual(sample["index"], "native")
            self.assertEqual(sample["expert_slots"], 0)
            rows = summarize(source, sample)
            self.assertEqual([r["bit_exact"] for r in rows], [22, 22])
            self.assertIn(
                f"| [{label}](../runs/qwen4/524288/{path}) | "
                f"{sample['peak_process_bytes'] / 1e9:.2f} GB | "
                f"{rows[1]['first_s']:.2f} s | 22/22 |",
                lines,
            )

    def test_singleton_index_control(self):
        sample, runs = self.measured(ROOT / "65536", "index-check")
        self.assertEqual(sample["index"], "audit")
        self.assertEqual(sample["engine"], "rebuild")
        self.assertEqual([x["bit_exact"] for x in runs], [19])
        # First position of each question also checks the stock prompt path.
        self.assertEqual(len(sample["rounds"][0]["results"]), 4)

    def test_full_cache_and_long_answer(self):
        from .audit import compare_predictions

        d = ROOT / "131072"
        _, pair = self.measured(d, "full")
        self.assertEqual([row["bit_exact"] for row in pair], [25, 25])
        d = d / "long"
        original, ref, proof = [
            json.loads((d / f"{k}.json").read_bytes())
            for k in ["query", "reference", "audit"]
        ]
        self.assertEqual(compare_predictions(original, ref), proof["continuation"])
        self.assertEqual(proof["continuation"]["visible_tokens"], 80)
        lines = (ROOT.parents[1] / "docs/qwen4-readers.md").read_text().splitlines()
        for mode, title in (
            ("full", "All resident"),
            ("rebuild", "Selected from disk"),
        ):
            sample, rows = self.measured(d, mode)
            self.assertEqual([row["bit_exact"] for row in rows], [80, 80])
            row = rows[1]
            self.assertIn(
                f"| [{title}](../runs/qwen4/131072/long/{mode}.json) | {sample['peak_process_bytes'] / 1e9:.2f} GB | {sample['peak_mlx_bytes'] / 1e9:.2f} GB | {row['first_s']:.2f} s | {row['decode_tok_s']:.2f} tok/s | {row['disk_read_gb']:.2f} GB |",
                lines,
            )
        with self.assertRaisesRegex(ValueError, "Answer changed"):
            self.measured(d, "omlx")
        _, other = self.measured(d, "omlx", True)
        self.assertEqual([row["matching_ids"] for row in other], [0, 1])
