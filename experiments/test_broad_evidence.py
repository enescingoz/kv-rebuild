"""Tests for a bounded, chronological choice of excerpts."""

import unittest

from broad_evidence import cost, pick

DATE = "2024/03/02 (Sat) 12:00"
QUESTION = "How many sketchbooks did I buy at the market?"


def row(i, text):
    return {"date": DATE, "session": i, "role": "user", "text": text}


class BudgetTests(unittest.TestCase):
    def test_round_robin_and_time_order(self):
        rows = [
            row(10, "I saw a sketchbook."),
            row(2, "I buy sketchbooks at the market."),
            row(2, "I buy more sketchbooks at the market."),
        ]
        limit = cost(rows[1:], DATE, QUESTION)
        for diverse, expected in [(False, rows[1:]), (True, rows[:2])]:
            kept = pick(rows, [2, 10], DATE, QUESTION, limit, diverse)
            self.assertEqual(kept, expected)
            self.assertLessEqual(cost(kept, DATE, QUESTION), limit)

    def test_fail_closed_on_bad_metadata(self):
        row0 = row(1, "I bought one sketchbook.")
        future = {**row0, "date": "2024/03/03 (Sun) 12:00"}
        for hits, source in [([2], row0), ([1, 1], row0), ([1], future)]:
            with self.assertRaises(ValueError):
                pick([source], hits, DATE, QUESTION, 500, True)

    def test_charge_for_escaping_and_ids(self):
        rows = [row(i, 'The "market" <map>\n') for i in range(12)]
        limit = cost(rows[:10], DATE, QUESTION)
        for size, n in [(limit, 10), (limit - 1, 9)]:
            kept = pick(rows, list(range(12)), DATE, QUESTION, size, True)
            self.assertEqual(len(kept), n)
            self.assertLessEqual(cost(kept, DATE, QUESTION), size)


class LiveSelection(unittest.TestCase):
    def test_extra_source_is_from_the_actual_tape(self):
        from unittest.mock import patch

        import broad_reader
        from test_turn_calendar import history

        entries = [
            (DATE, [("user", "I enjoyed the walk to the empty park.")])
            for _ in range(5)
        ]
        entries.append((DATE, [("user", "I buy sketchbooks at the market.")]))
        tape, tok, bounds, dates, sessions = history(*entries)
        with patch("broad_reader.rank", return_value=list(range(6))):
            selected = broad_reader.evidence(
                tape, tok, bounds, dates, sessions, QUESTION, DATE
            )
            self.assertIn(5, [r["session"] for r in selected])
            for r in selected:
                start, end = r["span"]
                lo, hi = bounds[r["session"]]
                self.assertTrue(lo <= start < end <= hi)
                self.assertEqual(tok.decode(tape.read(start, end)), r["text"])
            sessions[5][0]["content"] = "Different source"
            with self.assertRaises(ValueError):
                broad_reader.evidence(
                    tape, tok, bounds, dates, sessions, QUESTION, DATE
                )

    def test_future_decoys_and_too_few_sessions(self):
        from unittest.mock import patch

        import broad_reader
        from test_turn_calendar import history

        future = "2024/03/03 (Sun) 12:00"
        entries = [(DATE, [("user", f"I buy {i} sketchbooks.")]) for i in range(7)]
        expected = broad_reader.evidence(*history(*entries), QUESTION, DATE)
        self.assertTrue(expected)
        extra = (future, [("user", QUESTION * 10)])
        self.assertEqual(
            expected, broad_reader.evidence(*history(*entries, extra), QUESTION, DATE)
        )
        with patch("broad_reader.bounded_citations.read") as read:
            result = broad_reader.answer(
                None, *history(*entries[:4], extra), QUESTION, DATE
            )
            self.assertEqual(result["status"], "insufficient_history")
            read.assert_not_called()
