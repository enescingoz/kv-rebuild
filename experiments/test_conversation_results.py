"""Audit saved public scores and case pairing without downloading conversations."""

import json
import unittest
from collections import Counter

from answer_support import summary as support_summary
from dense_reference import digest
from focused_qa import summarize as focused_summary
from longmemeval import DATA_SHA
from longmemeval_qa import summarize
from test_dense_results import ROOT, report


class PublicResults(unittest.TestCase):
    def test_pair_search_results_by_input_and_question(self):
        old = json.loads((ROOT.parent / "dev" / "longmemeval.json").read_bytes())
        new = report("public-qa")
        self.assertTrue(old["complete"] and new["complete"])
        self.assertEqual(new["sha256"]["dataset"], DATA_SHA)
        self.assertEqual(new["sha256"]["dataset"], old["data_sha256"])
        self.assertEqual(new["sha256"]["dense"], old["encoder_sha256"])
        self.assertEqual(new["sha256"]["tokenizer"], old["tokenizer_sha256"])
        self.assertEqual(len(new["archives"]), 13)
        for left, right in zip(old["archives"], new["archives"], strict=True):
            self.assertEqual(left["tape_sha256"], right["tape_sha256"])
            self.assertEqual(right["tokens_verified"], 4194304)
        self.assertEqual(new["summary"], summarize(new["queries"]))
        self.assertEqual([r["row"] for r in new["queries"]], list(range(500)))
        positive = [r for r in new["queries"] if not r["unanswerable"]]
        self.assertEqual(len(positive), 470)
        for before, after in zip(old["queries"], positive, strict=True):
            self.assertEqual(before["row"], after["row"])
            for k, scope in (("original", "own"), ("pooled", "mixed")):
                self.assertEqual(
                    before[k]["hybrid"], after["methods"]["baseline"][scope]
                )
        stats = new["summary"]["all"]
        self.assertEqual(stats["fused"]["own"], [156, 435, 461])
        self.assertEqual(stats["fused"]["mixed"][1:], [304, 345])

    def test_focused_answers_and_verifier(self):
        ranks = report("public-qa")
        answers = report("focused-qa")
        checks = report("answer-support")
        for run in (answers, checks):
            self.assertEqual(run["sha256"]["rankings"], digest(ROOT / "public-qa.json"))
            self.assertEqual(run["sha256"]["reader"], ranks["sha256"]["reader"])
        self.assertEqual(answers["summary"], focused_summary(answers["queries"]))
        self.assertEqual(checks["summary"], support_summary(checks["queries"]))
        errors = Counter()
        for r, a, v in zip(
            ranks["queries"], answers["queries"], checks["queries"], strict=True
        ):
            self.assertEqual((r["row"], a["row"]), (v["row"], v["row"]))
            self.assertEqual(a["abstained"], v["abstained"])
            if not a["unanswerable"]:
                self.assertEqual(a["exact"], v["exact"])
                present = r["methods"]["fused"]["own"] <= 5
                self.assertEqual(a["exact_with_sessions"], a["exact"] and present)
                if not a["exact"]:
                    errors[present, a["reference_in_evidence"]] += 1
        self.assertEqual(sum(errors.values()), 360)
        self.assertEqual((errors[True, False], errors[True, True]), (218, 111))

    def test_scoped_branches_against_sequential_history(self):
        from conversation_rewind import summary

        data = report("conversation-rewind")
        ranks = report("public-qa")
        self.assertEqual(
            data["identity"]["rankings_sha256"], digest(ROOT / "public-qa.json")
        )
        self.assertEqual(data["summary"], summary(data["rows"]))
        sampled = 0
        previous = -1
        for a, b in zip(data["rows"], ranks["queries"], strict=True):
            self.assertEqual(a["row"], b["row"])
            self.assertEqual(a["session"], b["methods"]["fused"]["sessions"][0])
            self.assertGreater(a["end"], 0)
            self.assertLessEqual(a["end"], a["history_tokens"])
            self.assertEqual("sequential" in a, a["pool"] != previous)
            previous = a["pool"]
            if "sequential" in a:
                self.assertEqual(a["sequential"], a["candidate"])
                self.assertEqual(a["candidate"]["logits_count"], 4 * 151936)
                sampled += 1
        self.assertEqual(sampled, 13)
        self.assertEqual(len(data["rows"]), 500)
