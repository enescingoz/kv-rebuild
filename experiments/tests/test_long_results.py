"""Audit coverage, paired retrieval decisions and local reader scores from saved results."""

import json
import unittest
from pathlib import Path

from answer_support import summary as abstention_summary
from dense_reference import digest
from focused_qa import focus
from focused_qa import summarize as focused_summary
from longmemeval import DATA_SHA
from longmemeval_qa import summarize

ROOT = Path(__file__).resolve().parents[2] / "runs"


def read(name):
    return json.loads((ROOT / "overnight" / f"{name}.json").read_bytes())


class LongQA(unittest.TestCase):
    def test_no_regression_in_frozen_control(self):
        ref = json.loads((ROOT / "dev" / "longmemeval.json").read_bytes())
        result = read("public-qa")
        self.assertEqual(result["sha256"]["dataset"], DATA_SHA)
        self.assertEqual(len(result["archives"]), 13)
        self.assertEqual(
            [r["tape_sha256"] for r in result["archives"]],
            [r["tape_sha256"] for r in ref["archives"]],
        )
        self.assertTrue(
            all(r["tokens_verified"] == 4194304 for r in result["archives"])
        )
        self.assertEqual([r["row"] for r in result["queries"]], list(range(500)))
        self.assertEqual(summarize(result["queries"]), result["summary"])
        positive = [r for r in result["queries"] if not r["unanswerable"]]
        self.assertEqual(len(positive), 470)
        for row, old in zip(positive, ref["queries"], strict=True):
            self.assertEqual(row["row"], old["row"])
            for name in ("baseline", "fused"):
                r = row["methods"][name]
                self.assertEqual(len(set(r["sessions"])), 5)
                self.assertNotIn("answer", r)
            self.assertEqual(
                row["methods"]["baseline"]["own"], old["original"]["hybrid"]
            )
            self.assertEqual(
                row["methods"]["baseline"]["mixed"], old["pooled"]["hybrid"]
            )

    def test_reader_follows_saved_sessions(self):
        focused = read("focused-qa")
        self.assertEqual(
            focused["sha256"]["rankings"], digest(ROOT / "overnight" / "public-qa.json")
        )
        self.assertEqual(focused["archives"], 13)
        self.assertEqual(focused_summary(focused["queries"]), focused["summary"])
        for a, b in zip(read("public-qa")["queries"], focused["queries"], strict=True):
            self.assertEqual(
                (a["row"], a["type"], a["unanswerable"]),
                (b["row"], b["type"], b["unanswerable"]),
            )
            self.assertNotIn("answer", b)
            if not b["unanswerable"]:
                self.assertEqual(
                    b["exact_with_sessions"],
                    b["exact"] and a["methods"]["fused"]["own"] <= 5,
                )

    def test_rejections_reduce_coverage(self):
        report = read("answer-support")
        self.assertEqual(report["summary"], abstention_summary(report["queries"]))
        self.assertEqual(len(report["queries"]), 500)
        for old, new in zip(
            read("focused-qa")["queries"], report["queries"], strict=True
        ):
            for k in ("row", "exact", "contains", "f1", "abstained"):
                self.assertEqual(old.get(k), new.get(k))
        for field in ("verbatim", "verifier", "both"):
            self.assertLess(
                report["summary"][field]["exact"], report["summary"]["always"]["exact"]
            )
            self.assertGreater(
                report["summary"][field]["correct_abstentions"],
                report["summary"]["always"]["correct_abstentions"],
            )

    def test_focus_preserves_user_turns_and_sorts_sessions(self):
        sessions = [
            "2026/01/02\nuser: moved to Leeds\nassistant: great idea",
            "2026/01/01\nuser: originally in York",
        ]
        doc = focus("Where do I live?", sessions)
        self.assertLess(doc.index("York"), doc.index("Leeds"))
        self.assertNotIn("great idea", doc)
        self.assertIn("great idea", focus("What did you think?", sessions))
