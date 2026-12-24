"""The primary score requires both counterfactual predictions, without restricting argmax."""

import unittest
from copy import deepcopy

from swapped_facts import ARMS, COUNT, summarize


def row(label, top=None):
    return {
        "top": label if top is None else top,
        "digit_logits": [int(i == label) for i in range(COUNT)],
    }


class SwappedTests(unittest.TestCase):
    def setUp(self):
        a = list(range(COUNT))
        b = a[1:] + [a[0]]
        self.fixture = {"digits": a, "labels": [a, b]}
        self.rows = [
            {k: [row(i) for i in labels] for k in ARMS} for labels in (a, b, a)
        ]

    def test_right_before_and_after(self):
        result = summarize(self.rows, self.fixture)
        for r in result.values():
            self.assertEqual(
                (r["correct"], r["both"], r["margin_reversals"]), (20, 10, 10)
            )
        self.assertEqual(result["slow"]["omission_hits_either"], 10)
        self.rows[1]["slow"] = deepcopy(self.rows[0]["slow"])
        r = summarize(self.rows, self.fixture)["slow"]
        self.assertEqual((r["correct"], r["both"], r["margin_reversals"]), (10, 0, 0))
        self.assertEqual(r["mean_margin"], 0)

    def test_digit_subset_does_not_give_full_credit(self):
        self.rows[0]["slow"][0] = row(0, top=999)
        r = summarize(self.rows, self.fixture)["slow"]
        self.assertEqual((r["correct"], r["both"], r["digit_only"]), (19, 9, 20))
        self.rows[0]["slow"][0]["digit_logits"][1] = 1
        r = summarize(self.rows, self.fixture)["slow"]
        self.assertEqual((r["digit_only"], r["margin_reversals"]), (19, 9))

    def test_wrong_reset_is_an_error(self):
        self.rows[2]["all"][0]["top"] = 999
        with self.assertRaisesRegex(ValueError, "reset"):
            summarize(self.rows, self.fixture)
