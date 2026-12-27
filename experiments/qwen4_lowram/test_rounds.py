"""Detect invalid acceptance, missing reads and broken cross-turn rollback."""

from copy import deepcopy
from unittest import TestCase

from .chat_report import summarize
from .corpus import STOP
from .rounds import DEMAND, MAX_KV, accepted
from .test_chat_report import saved


class VerificationTest(TestCase):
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
