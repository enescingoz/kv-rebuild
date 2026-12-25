import unittest

from judge_export import hypotheses


class ExportTests(unittest.TestCase):
    def test_policy_keeps_only_hypothesis_and_id(self):
        row = {
            "question_id": "test",
            "question": "q",
            "question_date": "today",
            "answer": "private",
        }
        case = {"question": "q", "date": "today"}
        jobs = [("restricted", 0, case), ("control", 0, case)]
        preds = [
            {"status": "invalid", "text": ""},
            {"status": "answered", "text": "yellow"},
        ]
        for mode, want in (("restricted", ""), ("all_dates", "yellow")):
            actual, totals = hypotheses([row], jobs, preds, mode)
            self.assertEqual(actual, [{"question_id": "test", "hypothesis": want}])
            self.assertEqual(sum(totals.values()), 1)
        preds[0]["status"] = "unknown"
        self.assertEqual(
            hypotheses([row], jobs, preds, "restricted")[0][0]["hypothesis"], "Unknown"
        )
        with self.assertRaises(ValueError):
            hypotheses([row], jobs * 2, preds * 2, "all_dates")
        with self.assertRaises(ValueError):
            hypotheses([row], jobs[1:], preds[1:], "all_dates")
