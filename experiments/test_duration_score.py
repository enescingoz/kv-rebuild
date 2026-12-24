import unittest

from duration_score import allowed, compare, quantity


class DurationTests(unittest.TestCase):
    def test_only_explicit_alternatives(self):
        s = "6 days ago. 7 days (including the last day) is also acceptable."
        q = "How many days ago did I visit Rome?"
        self.assertEqual(allowed(s, "days"), [6, 7])
        for text in ("6 days", "7", "6 days ago.", "7 days!"):
            self.assertTrue(compare(q, text, s)["match"])
        for text in (
            "6 weeks",
            "5 days",
            "6 or 7",
            "67",
            "maybe 6",
            "Unknown",
            "6.5",
            "-6",
        ):
            self.assertFalse(compare(q, text, s)["match"])
        self.assertFalse(compare(q, "7", "6 days")["match"])
        self.assertEqual(allowed("6 days or 16 days", "days"), [])
        self.assertEqual(allowed(s.replace("7 days", "8 days"), "days"), [])

    def test_explicit_unit_from_question(self):
        self.assertEqual(quantity("1 week", "weeks"), 1)
        self.assertEqual(quantity("2 months", "months"), 2)
        self.assertEqual(quantity(0, "days"), 0)
        self.assertIsNone(quantity("3 years", "months"))
