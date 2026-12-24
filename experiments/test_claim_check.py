"""Check the limits of the experimental citation rule and lock the negative control."""

import json
import unittest
from pathlib import Path

from claim_audit import paired
from claim_check import decide

BASE = Path(__file__).resolve().parent


class ClaimTests(unittest.TestCase):
    def setUp(self):
        self.date = "2024/03/19 (Tue) 14:02"
        self.q = "What size of bandage did I buy?"
        self.item = {
            "role": "user",
            "text": "I bought a medium bandage.",
            "date": self.date,
        }
        self.reply = {"status": "answered", "text": "medium", "indices": [0]}

    def test_only_cited_eligible_sources(self):
        self.assertEqual(
            decide(self.q, self.date, [self.item], self.reply).indices, (0,)
        )
        for change in [
            {"role": "assistant"},
            {"date": "2024/03/19 (Tue) 16:00"},
            {"text": "I bought a small bandage."},
            {"text": "I might buy a medium bandage."},
        ]:
            self.assertIsNone(
                decide(
                    self.q,
                    self.date,
                    [dict(self.item, **change), self.item],
                    self.reply,
                )
            )
        self.assertIsNone(
            decide(self.q, self.date, [self.item], dict(self.reply, indices=[-1]))
        )

    def test_standalone_control(self):
        baseline = json.loads(
            (BASE.parent / "runs/research/claim-unseen.json").read_bytes()
        )
        new = paired(BASE / "fixtures/notes-unseen.json", None)
        self.assertEqual(new, baseline["results"])
        groups = new["arithmetic"]["counts"]
        self.assertEqual(sum(x["stories"] for x in groups.values()), 24)
        self.assertEqual(sum(x["pairs"] for x in groups.values()), 3)
