"""A wrong retrieval must never turn into an end-to-end match."""

import unittest
from types import SimpleNamespace

from rewind_trial import compare, summary


class SemanticGrading(unittest.TestCase):
    def test_scoring_preserves_search_misses(self):
        case = SimpleNamespace(evidence=((12, 20),), answer="Joe")
        reference = {
            "span": [12, 20],
            "reference": {
                "tokens": [2, 1],
                "logits_sha256": "x",
                "kv_sha256": "y",
                "hidden_sha256": "z",
            },
        }
        rows = []
        for spans in ([(12, 20)], [(2, 8)], []):
            row = {"found": spans, "search_s": 1.0, "known_offset_exact": True}
            if spans:
                for name in ("resume", "read"):
                    row[name] = {
                        "signature": reference["reference"],
                        "reply": {"name": "Joe"},
                        "prepare_s": 0.5,
                        "answer_s": 0.25,
                        "continue_s": 2.0,
                    }
            compare(row, case, reference)
            rows.append(row)
        stats = summary(rows)
        self.assertEqual(stats["queries"], 3)
        self.assertEqual(stats["no_unique_span"], 1)
        self.assertEqual(stats["known_offset_exact"], 3)
        self.assertEqual(stats["resume"]["exact"], 1)
        self.assertEqual(stats["resume"]["total_answers_correct"], 2)
        self.assertEqual(stats["resume"]["answer_correct"], 1)
        self.assertEqual(stats["resume"]["median_to_answer_s"], 1.75)
