"""Counterfactual changes to action type, source ownership and calendar boundaries."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace

from action_counts import calculate, window
from noun_types import NounTypes
from operands import Turn
from turn_calendar import timestamp

NOW = "2024/03/28 (Thu) 10:00"


class Actions(unittest.TestCase):
    def ask(self, q, bodies, taxonomy=None):
        turns = [
            Turn(i, 0, f"2024/03/{i + 1:02d} (Mon) 12:00", "user", s)
            for i, s in enumerate(bodies)
        ]
        return calculate(q, NOW, turns, taxonomy=taxonomy)

    def test_scope(self):
        for period, start, end in [
            ("last month", "2024-02-01", "2024-02-29"),
            ("this month", "2024-03-01", "2024-03-28"),
            ("in December", "2023-12-01", "2023-12-31"),
        ]:
            _, a, b = window("requests " + period, timestamp(NOW).date())
            self.assertEqual((a.isoformat(), b.isoformat()), (start, end))

    def test_scoped_conflicts(self):
        q = "How many days ago did I buy the bicycle?"
        earlier = "2024/03/23 (Sat) 10:00"
        later = "2024/03/24 (Sun) 10:00"
        selected = Turn(0, 0, earlier, "user", "Yesterday I bought my bicycle.")

        def check(text, at=later):
            extra = Turn(1, 1, at, "user", text)
            return calculate(q, NOW, [extra, selected], scoped=True)

        self.assertEqual(check("I am not sure which movie I saw.").number, 6)
        correction = "I recorded the wrong date for the bicycle."
        self.assertIsNone(check(correction))
        self.assertIsNone(check("Maybe the bicycle was borrowed."))
        for date in ("2024/03/20 (Wed) 10:00", "2024/03/29 (Fri) 11:00"):
            self.assertEqual(check(correction, date).number, 6)

    def test_sum(self):
        q = "How many bags did I pack this month?"
        bodies = [
            "I packed 2 bags today.",
            "I packed 4 bags.",
            "My friend packed 6 bags.",
            "I considered packing 8 bags.",
            "I packed 3 boxes.",
            "I packed 17 bags on February 10.",
        ]
        decision = self.ask(q, bodies)
        self.assertEqual(decision.number, 6)
        self.assertEqual([s.session for s in decision.sources], [0, 1])
        self.assertIsNone(self.ask(q, [*bodies, "I packed either 2 or 3 more bags."]))

    def test_type(self):
        q = "How many different instruments did I play in March?"
        bodies = [
            "I played chess.",
            "I played the flute.",
            "I played the flute again.",
            "I played the piano.",
        ]
        self.assertIsNone(self.ask(q, bodies))
        taxonomy = SimpleNamespace(member=lambda w, _: "chess" not in w)
        self.assertEqual(self.ask(q, bodies, taxonomy).number, 2)

    @unittest.skipUnless(os.getenv("WORDNET"), "Optional WordNet corpus")
    def test_wordnet(self):
        taxonomy = NounTypes(Path(os.environ["WORDNET"]))
        self.assertTrue(taxonomy.member(["guitar"], ["instrument"]))
        self.assertFalse(taxonomy.member(["chess"], ["instrument"]))
        self.assertIsNone(taxonomy.member(["unseen987"], ["instrument"]))
