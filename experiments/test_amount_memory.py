"""Counterfactual changes should affect only the count they describe."""

import unittest

from amount_trial import NOW, predict

A = "2024/03/01 (Fri) 16:00"
B = "2024/03/02 (Sat) 16:00"
C = "2024/03/15 (Fri) 11:00"


def ask(question, *events):
    result, _ = predict(
        question,
        NOW,
        [x[0] for x in events],
        [[{"role": role, "content": text}] for _, role, text in events],
    )
    return result.value


class Counts(unittest.TestCase):
    def test_time_actor_and_scope(self):
        q = "How many maps do I have in my desk?"
        old = (A, "user", "I have five maps in my desk.")
        new = (B, "user", "I have eight maps in my desk.")
        for decoy in [
            (B, "assistant", "I have 9 maps in my desk."),
            (C, "user", "I have 9 maps in my desk."),
            (B, "user", "I have 9 maps in my car."),
        ]:
            self.assertEqual(ask(q, new, old, decoy), 8)
        self.assertEqual(ask(q, (A, *new[1:]), (B, *old[1:])), 5)
        self.assertIsNone(ask(q, (B, *old[1:]), new))

    def test_addition_and_negation(self):
        q = "How many maps did I buy?"
        first = (A, "user", "I bought 12 maps.")
        for n in (0, 3, 6, 99):
            second = (B, "user", f"I bought {n} more maps.")
            self.assertEqual(ask(q, first, second), 12 + n)
        self.assertIsNone(ask(q, first, (B, "user", "I bought some more maps.")))
        self.assertIsNone(ask(q, (B, "user", "I did not buy 12 maps.")))
        self.assertIsNone(ask(q, first, (B, *first[1:])))

    def test_balances_and_retractions(self):
        q = "How many maps do I own?"
        before = (A, "user", "I own 12 maps.")
        for change, expected in [
            ("I sold 4 maps.", 8),
            ("I bought two maps.", 14),
            ("I sold 13 maps.", None),
            ("I was wrong about the maps.", None),
        ]:
            self.assertEqual(ask(q, before, (B, "user", change)), expected)

    def test_summary_and_duplicate(self):
        q = "How many maps did I print?"
        event = (A, "user", "I printed four maps on March 1.")
        self.assertEqual(ask(q, event, (B, *event[1:])), 4)
        self.assertEqual(ask(q, event, (B, "user", "I printed 4 maps in total.")), 4)
        self.assertEqual(ask(q, event, (B, "user", "Correction, I printed 2 maps.")), 2)

    def test_later_sentence_flags_an_unresolved_overlap(self):
        q = "How many matches did I watch?"
        first = (A, "user", "I watched six matches on TV.")
        for uncertainty in [
            "Those might overlap.",
            "I forget whether I mentioned those before.",
        ]:
            second = (B, "user", "I watched two matches. " + uncertainty)
            self.assertIsNone(ask(q, first, second))
