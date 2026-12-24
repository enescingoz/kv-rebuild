"""Do not replace a disputed update with an older answer under the cautious rule."""

import unittest
from dataclasses import replace

from quote_filter import verify
from report_pairs import row, stamp
from report_reader import Quote


class FilterTests(unittest.TestCase):
    def test_disputed_update(self):
        data = [row(4, 5, "Check in at hall A."), row(5, 7, "Check in at hall B.")]
        old = Quote(0, 17, 18, 0, 5)
        new = Quote(1, 17, 18, 0, -1)

        def choose(rows, rule):
            return verify(data, stamp(12), rows, "last", rule)

        self.assertEqual(choose([new, old], "raw"), new)
        self.assertEqual(choose([new, old], "yes"), old)
        self.assertIsNone(choose([old, new], "supported"))
        self.assertEqual(choose([replace(new, relevance=-5), old], "supported"), old)
        self.assertIsNone(choose([], "yes"))
        with self.assertRaises(ValueError):
            choose([replace(old, relevance=float("nan"))], "yes")
