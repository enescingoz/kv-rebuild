"""Operand safety and arithmetic counterfactuals."""

import unittest

from number_evidence import Pointer, direct, events, execute, operands

DATE = "2024/03/02 (Sat) 12:00"


def item(i, text):
    return {"session": i, "date": DATE, "turn": 0, "role": "user", "text": text}


def example(*texts):
    return {
        "question": "How many tickets did I buy?",
        "date": DATE,
        "hits": list(range(len(texts))),
        "records": [item(i, t) for i, t in enumerate(texts)],
    }


class NumberTests(unittest.TestCase):
    def test_require_distinct_turns_and_valid_pointers(self):
        case = example("I bought two tickets for 43 dollars.", "I bought 4 tickets.")
        table = operands(case)
        self.assertEqual(execute(case, table, "sum", [0, 1]), 6)
        self.assertEqual(execute(case, table, "difference", [1, 0]), 2)
        self.assertIsNone(direct(case, table))
        for ids in ([1, 1], [0, 2], [0, True], [0, -1], [0, 3], [1]):
            with self.assertRaises(ValueError):
                execute(case, table, "sum", ids)
        for ref in (Pointer(0, 0, 1), Pointer(-1, 0, 1)):
            with self.assertRaises(ValueError):
                execute(case, [ref], "read", [0])

    def test_disallow_future_numbers_and_quoted_assistant_values(self):
        case = example("I bought 7 tickets.", "I bought 9 tickets.")
        case["records"][1]["role"] = "assistant"
        table = operands(case)
        self.assertEqual(direct(case, table), (7, 0))
        case["records"][0]["date"] = "2024/03/03 (Sun) 12:00"
        with self.assertRaises(ValueError):
            operands(case)
        with self.assertRaises(ValueError):
            execute(case, table, "read", [0])

    def test_keep_events_with_no_quantity(self):
        case = example(
            "I bought tickets.", "I paid $4.50 for my tickets.", "Did I buy 8 tickets?"
        )
        self.assertEqual(operands(case), [])
        self.assertIn(0, events(case))
