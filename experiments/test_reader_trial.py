"""Keep the answer key outside the reader and exercise session boundaries."""

import unittest
from types import SimpleNamespace

import numpy as np

from reader_trial import score, select


class ReaderTests(unittest.TestCase):
    def test_top_five_stay_in_scope(self):
        tape = SimpleNamespace(read=lambda a, b: np.arange(a, b))
        decoder = SimpleNamespace(decode=lambda ids, skip_special_tokens: ids)
        bounds = [(i, i + 1) for i in range(25, 31)]
        hits = [5, 3, 4, 2, 1]
        self.assertEqual(
            select(tape, decoder, bounds, hits), [[30], [28], [29], [27], [26]]
        )
        for invalid in ([-1, 1, 2, 3, 4], [0, 1, 2, 3, 6], hits[:4], [1, 2, 3, 4, 4]):
            with self.assertRaises(ValueError):
                select(tape, decoder, bounds, invalid)

    def test_grade_only_after_generation(self):
        pred = [
            {"text": text, "prompt": 31, "seconds": 0.1} for text in ("red", "Unknown")
        ]
        samples = [{"question": "Q", "date": "today", "evidence": "red ball"}] * 2
        labels = [
            {
                "question": "Q",
                "question_date": "today",
                "question_type": "user",
                "question_id": key,
                "answer": "Red!",
            }
            for key in ("x", "x_abs")
        ]
        ranks = [{"row": 0, "methods": {"fused": {"own": 6}}}, {"row": 1}]
        pos, neg = score(pred, samples, labels, ranks)
        self.assertTrue(pos["exact"])
        self.assertFalse(pos["exact_with_sessions"])
        self.assertTrue(neg["abstained"])
        for r in (pos, neg):
            for k in ("question", "answer", "text", "evidence", "question_id"):
                self.assertNotIn(k, r)
        with self.assertRaises(ValueError):
            score(pred[:1], samples, labels, ranks)
        with self.assertRaises(ValueError):
            score(pred, samples, labels, ranks[::-1])


if __name__ == "__main__":
    unittest.main()
