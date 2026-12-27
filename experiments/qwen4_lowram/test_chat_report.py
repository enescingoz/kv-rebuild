"""Check the four-turn, single-user comparison without loading the model."""

import copy
import json
from pathlib import Path
from unittest import TestCase

from .audit import compare_predictions
from .chat_report import summarize

CHAT = Path(__file__).resolve().parents[2] / "runs/qwen4/524288/chat"


def saved(name):
    return json.loads((CHAT / (name + ".json")).read_bytes())


class ChatReportTest(TestCase):
    def setUp(self):
        self.reference = saved("reference")

    def test_end_to_end(self):
        audit = saved("audit")
        for label, index, slots, peak, first, rate, overall, gap in (
            ("base", "native", 0, 4.03, 2.52, 3.19, 2.67, 429),
            ("index", "fused", 0, 4.03, 2.41, 4.03, 3.20, 350),
            ("s80", "fused", 80, 9.68, 4.54, 4.25, 2.75, 318),
            ("s192", "fused", 192, 17.04, 5.61, 0.41, 0.37, 5200),
        ):
            with self.subTest(label=label):
                trial = saved(label)
                self.assertEqual(trial["expert_slots"], slots)
                self.assertEqual(trial["index"], index)
                self.assertEqual(trial["workers"], 4)
                self.assertEqual(trial["prefix"], 524288)
                self.assertEqual(
                    trial["checkpoint_sha256"], audit["archive"]["checkpoint_sha256"]
                )
                self.assertEqual(
                    compare_predictions(trial, self.reference), audit["continuation"]
                )
                stats = summarize(trial, self.reference)
                self.assertEqual(stats["turns"], 4)
                self.assertEqual(stats["matched_predictions"], 176)
                self.assertEqual(stats["visible_tokens"], 173)
                self.assertEqual(stats["reply_tokens"], 160)
                self.assertEqual(trial["results"][3]["answer"], "KITE-742")
                self.assertFalse(trial["results"][2]["steps"][-1]["stop"])
                self.assertEqual(round(stats["process_gb"], 2), peak)
                self.assertLess(stats["process_gb"], 18 if slots == 192 else 10)
                self.assertEqual(round(stats["median_first_s"], 2), first)
                self.assertEqual(round(stats["reply_decode_tok_s"], 2), rate)
                self.assertEqual(round(stats["session_output_tok_s"], 2), overall)
                self.assertEqual(round(stats["p95_gap_ms"]), gap)
                self.assertEqual(round(stats["decode_requested_kv_mb"], 2), 37.94)
                self.assertEqual(round(stats["decode_requested_experts_mb"], 2), 566.23)

    def test_repeated_sessions(self):
        for i, expected in enumerate((5.80, 3.46, 3.69), 1):
            with self.subTest(i=i):
                sample = saved(f"repeat/{i}")
                self.assertEqual(sample["expert_slots"], 32)
                self.assertEqual(sample["scratch_mib"], 384)
                self.assertEqual(sample["index"], "fused")
                stats = summarize(sample, self.reference)
                self.assertEqual(stats["matched_predictions"], 176)
                self.assertEqual(round(stats["reply_decode_tok_s"], 2), expected)
                self.assertLess(stats["process_gb"], 6.55)

    def test_warm_followups(self):
        for name, warm in (
            ("before", False),
            ("on", True),
            ("rerun", True),
            ("after", False),
        ):
            trial = saved("prompts/" + name)
            with self.subTest(name=name):
                stats = summarize(trial, self.reference)
                self.assertIs(trial["warm_prompts"], warm)
                self.assertEqual(trial["expert_slots"], 64)
                self.assertEqual(trial["scratch_mib"], 384)
                self.assertEqual(stats["matched_predictions"], 176)
                self.assertLess(stats["process_gb"], 10)
                self.assertEqual(stats["prompt_requested_experts_gb"], 22.106013696)
                self.assertEqual(
                    stats["prompt_read_experts_gb"],
                    13.831962624 if warm else 20.895694848,
                )
                prompt = trial["results"][2]["steps"][0]
                self.assertEqual(
                    prompt["expert_file_bytes"], 4110483456 if warm else 7456555008
                )
                self.assertEqual(prompt["expert_bytes"], 7456555008)
        trial = saved("prompts/on")
        # Each CLI run starts cold. It cannot claim a free first prompt.
        trial["results"][0]["steps"][0]["expert_file_bytes"] = 0
        with self.assertRaisesRegex(ValueError, "Invalid prompt reads"):
            summarize(trial, self.reference)

    def test_negative_controls(self):
        original = saved("s80")
        for target, field, value in (
            ("session", "expert_slots", 0),
            ("session", "peak_process_bytes", -1),
            ("session", "setup_seconds", float("inf")),
            ("turn", "submit_to_first_s", 0),
            ("turn", "decode_visible_per_s", 70.0),
            ("turn", "device_busy_percent", [110]),
            ("step", "logits_sha256", "4" * 64),
            ("step", "expert_file_bytes", 1),
            ("step", "expert_bytes", 0),
        ):
            with self.subTest(field=field):
                candidate = copy.deepcopy(original)
                turn = candidate["results"][2]
                data = {"session": candidate, "turn": turn, "step": turn["steps"][6]}
                data[target][field] = value
                with self.assertRaises(ValueError):
                    summarize(candidate, self.reference)

    def test_short_chats_are_not_sustained_speed_tests(self):
        early = CHAT.parents[1] / "65536/chat"
        with self.assertRaisesRegex(ValueError, "64 visible"):
            summarize(
                *[
                    json.loads((early / name).read_bytes())
                    for name in ("query.json", "reference.json")
                ]
            )
