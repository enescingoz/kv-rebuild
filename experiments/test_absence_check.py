import unittest

from absence_check import checked


def check(question, text, answer="0", role="user"):
    return checked(
        question,
        {
            "status": "answered",
            "text": answer,
            "sources": [{"role": role, "text": text}],
        },
    )["status"]


class AbsenceTests(unittest.TestCase):
    def test_explicit_zero_and_negative(self):
        q = "How many paid subscriptions do I have?"
        for witness in (
            "I have zero paid subscriptions.",
            "I have 0 paid subscriptions.",
            "I have no paid subscriptions.",
        ):
            self.assertEqual(check(q, witness), "answered")
        self.assertEqual(
            check("How often do I play chess?", "I never play chess.", "never"),
            "answered",
        )
        self.assertEqual(
            check(
                "How many bronze tickets remain?",
                "Of my bronze tickets none remain.",
                "None.",
            ),
            "answered",
        )

    def test_absence_is_not_a_zero(self):
        q = "How many paid subscriptions do I have?"
        for decoy in (
            "I have paid subscriptions.",
            "I have no information on paid subscriptions.",
            "I have zero tickets. I also have paid subscriptions.",
            "I have no idea how many paid subscriptions I have.",
            "Do I have 0 paid subscriptions?",
            "I have zero tickets but two paid subscriptions.",
        ):
            self.assertEqual(check(q, decoy), "withheld")
        self.assertEqual(
            check(q, "You have zero paid subscriptions.", "none", "assistant"),
            "withheld",
        )
        for value in ("0.5", "10", "0,5", "00", "0:30"):
            self.assertEqual(
                check("How much did the bike cost?", f"The bike cost {value}."),
                "withheld",
            )

    def test_passes_other_replies_and_statuses(self):
        self.assertEqual(check("How much?", "The price was 0.5.", "0.5"), "answered")
        for s in ("unknown", "insufficient_history", "invalid"):
            self.assertEqual(checked("How many?", {"status": s}), {"status": s})
