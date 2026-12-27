"""Detect invalid acceptance, missing reads and broken cross-turn rollback."""

from copy import deepcopy
from unittest import TestCase

import numpy as np

from .chat_report import summarize
from .corpus import STOP
from .pack import paired_mask
from .rounds import DEMAND, MAX_KV, accepted
from .test_chat_report import saved


class VerificationTest(TestCase):
    def test_joint_panel_preserves_order_and_exact_visibility(self):
        rng = np.random.default_rng(1944)
        for base in (4096, 65536, 524288):
            for off in range(4):
                end = base + 2 + off
                ids = np.stack(
                    [rng.choice(n // 4, 512, replace=False) for n in (end - 1, end)]
                )
                order, positions, masks = paired_mask(ids, end)
                original = (order[:, None] * 4 + np.arange(4)).ravel()[: len(positions)]
                np.testing.assert_array_equal(positions % 64, original % 64)
                for j, n in enumerate((end - 1, end)):
                    seen = np.zeros(n, dtype=bool)
                    seen[(ids[j, :, None] * 4 + np.arange(4)).ravel()] = True
                    seen[n // 4 * 4 :] = True
                    np.testing.assert_array_equal(
                        original[masks[j, positions]], np.flatnonzero(seen)
                    )
                    self.assertEqual(masks[j].sum(), seen.sum())
                    for lane in range(64):
                        dst = positions[(positions % 64 == lane) & masks[j, positions]]
                        self.assertTrue(np.all(np.diff(dst) > 0))
        with self.assertRaises(ValueError):
            paired_mask(np.zeros((2, 512), dtype=int), 4098)
        ids = np.tile(np.arange(512), (2, 1))
        ids[0, 1] = 1024
        with self.assertRaises(ValueError):
            paired_mask(ids, 4100)

    def test_reject_wrong_inputs_and_stop(self):
        self.assertEqual(accepted(42, 42), 2)
        self.assertEqual(accepted(0, 0), 2)
        self.assertEqual(accepted(42, None), 1)
        self.assertEqual(accepted(42, 43), 1)
        for stop in STOP:
            self.assertEqual(accepted(stop, stop), 1)
            self.assertEqual(accepted(42, stop), 1)

    def test_after_rejection_and_limit(self):
        reference = saved("reference")
        for name in ("a1", "a2"):
            sample = saved("paired/" + name)
            self.assertIs(sample["mtp"], True)
            result = summarize(sample, reference)
            self.assertEqual(result["matched_predictions"], 176)
            self.assertEqual(result["verification_passes"], 93)
            self.assertEqual(result["verified_positions"], 185)
            self.assertEqual(result["accepted_proposals"], 66)
            self.assertEqual(result["visible_tokens_per_pass"], 159 / 93)
            self.assertEqual(sample["results"][3]["answer"], "KITE-742")
            long = sample["results"][2]
            self.assertIsNone(long["rounds"][-1]["proposal"])
            self.assertGreater(
                sum(sum(r["kv_bytes"]) for r in long["rounds"]),
                sum(step["kv_bytes"] for step in long["steps"][1:]),
            )
            self.assertLess(result["process_gb"], 10)

    def test_joint_sessions_and_corrupt_union_counts(self):
        total = 0
        turns = 0
        first, session = [], []
        for name, control, count, length, rate, requested, read in (
            ("handover", "reference", 176, 160, 11.38, 44.16, 31.69),
            ("coding", "paired/coding-reference", 166, 127, 10.71, 39.54, 29.75),
            ("correction", "correction/reference", 429, 268, 10.04, 38.92, 29.45),
        ):
            with self.subTest(name=name):
                q = saved("joint/" + name)
                ref = saved(control)
                stats = summarize(q, ref)
                total += stats["matched_predictions"]
                turns += stats["turns"]
                first.append(round(stats["median_first_s"], 2))
                session.append(round(stats["session_output_tok_s"], 2))
                self.assertEqual(q["prefix"], 524288)
                self.assertIs(q["joint_kv"], True)
                self.assertEqual(q["mtp_head"], "dual")
                self.assertEqual(q["expert_slots"], 32)
                self.assertEqual(stats["matched_predictions"], count)
                self.assertEqual(stats["reply_tokens"], length)
                self.assertEqual(round(stats["reply_decode_tok_s"], 2), rate)
                self.assertEqual(round(stats["process_gb"], 2), 7.14)
                self.assertEqual(round(stats["decode_requested_kv_mb"], 2), requested)
                self.assertEqual(round(stats["decode_read_kv_mb"], 2), read)
        self.assertEqual(total, 771)
        self.assertEqual(turns, 14)
        self.assertEqual(first, [1.82, 1.61, 1.42])
        self.assertEqual(session, [7.73, 7.48, 8.45])
        r = q["results"][0]["rounds"][0]
        for bad in (0, r["kv_union_bytes"] + 1, sum(r["kv_bytes"]) + 8192):
            r["kv_union_bytes"] = bad
            with self.assertRaisesRegex(ValueError, "Invalid shared KV"):
                summarize(q, ref)
        del r["kv_union_bytes"]
        with self.assertRaisesRegex(ValueError, "Missing or unexpected KV"):
            summarize(q, ref)

    def test_six_turn_correction(self):
        reference = saved("correction/reference")
        evidence = saved("correction/audit")
        self.assertEqual(evidence["continuation"]["logits"], 106529280)
        for name in ("ordinary", "checked"):
            trial = saved("correction/" + name)
            stats = summarize(trial, reference)
            self.assertEqual(stats["matched_predictions"], 429)
            self.assertEqual(stats["turns"], 6)
            self.assertEqual(stats["reply_tokens"], 268)
            self.assertEqual(
                trial["checkpoint_sha256"], evidence["archive"]["checkpoint_sha256"]
            )
            self.assertLess(stats["process_gb"], 8)
            self.assertEqual(trial["results"][4]["answer"], "Ü-129")
            # A correct projection doesn't guarantee instruction following.
            self.assertGreater(len(trial["results"][1]["answer"].split()), 2)
            for fact in ("Juniper", "V-804", "Ü-129", "Oxford", "10:51"):
                self.assertIn(fact, trial["results"][-1]["answer"])
        self.assertEqual(trial["mtp_head"], "audit")
        checks = [r for result in trial["results"] for r in result["rounds"]]
        self.assertEqual(len(checks), 243)
        self.assertTrue(all(len(r["kv_bytes"]) == 2 for r in checks))
        self.assertEqual(sum(2 - r["kept"] for r in checks), 63)
        single = saved("correction/ordinary")
        single["mtp_head"] = "dual"
        with self.assertRaisesRegex(ValueError, "Invalid MTP output"):
            summarize(single, reference)

    def test_control_and_coding_failure(self):
        raw = saved("paired/b1")
        baseline = summarize(raw, saved("reference"))
        self.assertEqual(baseline["matched_predictions"], 176)
        self.assertEqual(raw["prefix"], 524288)
        self.assertEqual(raw["results"][-1]["steps"][-1]["offset"], 524608)
        self.assertEqual(round(baseline["process_gb"], 2), 6.56)
        self.assertEqual(round(baseline["reply_decode_tok_s"], 2), 10.88)
        self.assertEqual(round(baseline["median_first_s"], 2), 0.97)
        control = saved("paired/coding-reference")
        stats = summarize(saved("paired/coding"), control)
        self.assertEqual(stats["matched_predictions"], 166)
        failed = saved("paired/coding-drift")
        self.assertEqual(
            failed["results"][2]["answer"], control["results"][2]["answer"]
        )
        self.assertNotEqual(
            failed["results"][3]["answer"], control["results"][3]["answer"]
        )
        with self.assertRaisesRegex(ValueError, "logits_sha256 on prediction 24"):
            summarize(failed, control)

    def test_restored_gate_order_matches_the_original_control(self):
        other = summarize(saved("paired/handover-fixed"), saved("reference"))
        self.assertEqual(other["matched_predictions"], 176)
        fresh = saved("paired/coding-fixed")
        control = saved("paired/coding-reference")
        stats = summarize(fresh, control)
        self.assertEqual(stats["matched_predictions"], 166)
        self.assertEqual(stats["accepted_proposals"], 61)
        self.assertEqual(stats["verification_passes"], 66)
        self.assertEqual(stats["reply_tokens"], 127)
        self.assertEqual(fresh["results"][3]["answer"], control["results"][3]["answer"])
        self.assertLess(stats["process_gb"], 10)

    def test_invalid_round_or_read(self):
        base = saved("paired/a1")
        ref = saved("reference")
        for field, value in (
            ("proposal", -1),
            ("proposal", 248320),
            ("proposal", None),
            ("kv_bytes", [MAX_KV + 8192, 8192]),
            ("kv_bytes", [8192]),
            ("expert_file_bytes", -1),
            ("expert_file_bytes", 1),
            ("expert_union_bytes", 3 * DEMAND),
        ):
            with self.subTest(field=field):
                trial = deepcopy(base)
                trial["results"][2]["rounds"][0][field] = value
                with self.assertRaises(ValueError):
                    summarize(trial, ref)
        for op in ("accept", "drop", "duplicate", "unmark", "forget"):
            with self.subTest(op=op):
                trial = deepcopy(base)
                row = trial["results"][2]
                rounds = row["rounds"]
                if op == "accept":
                    next(x for x in rounds[:-1] if x["kept"] == 1)["kept"] = 2
                elif op == "drop":
                    rounds.pop()
                elif op == "duplicate":
                    rounds.append(rounds[-1])
                elif op == "unmark":
                    trial["mtp"] = False
                else:
                    trial["results"][3]["start"] -= 1
                with self.assertRaises(ValueError):
                    summarize(trial, ref)
