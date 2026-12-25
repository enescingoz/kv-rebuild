"""Check source-bounded arithmetic, date scope, and invalid-reply handling."""

import unittest
from dataclasses import replace

from operands import Turn
from quantity_plan import Task, amounts, parse

NOW = "2025/04/11 (Fri) 09:00"


class QuantityTests(unittest.TestCase):
    def setUp(self):
        turns = [
            Turn(i, 0, NOW, "user", s)
            for i, s in enumerate(
                ("I bought 2 mugs yesterday.", "I bought three mugs on April 4.")
            )
        ]
        self.count = Task.select(turns, "How many mugs did I buy in total?", NOW)
        self.time = replace(self.count, question="How many days between my purchases?")

    def test_valid(self):
        for task, op, number in [
            (self.count, '["sum",[1,2],[2,3]]', 5),
            (self.count, '["count",1,2]', 2),
            (self.time, '["between",1,2]', 6),
            (self.time, '["since",2]', 7),
        ]:
            state, result = parse(task, op, "plan")
            self.assertEqual(state, "answered")
            self.assertEqual(result.answer, str(number))
        self.assertEqual(parse(self.count, '["answer",4,1,2]', "direct")[1].answer, "4")

    def test_invalid(self):
        for op in (
            "[true]",
            "[1,2]",
            '["count",1,1]',
            '["count",true]',
            '["count",0]',
            '["sum",[2,4]]',
            '["sum",[2,1.0]]',
            '["sum",[1,3]]',
            '["count",3]',
            '["since",1]',
            '["answer",4,1]',
            '{"name":"count"}',
            "",
        ):
            self.assertEqual(parse(self.count, op, "plan")[0], "invalid", op)
        self.assertEqual(parse(self.count, "[]", "plan")[0], "declined")
        fake = replace(self.time, rows=(replace(self.time.rows[0], day=None),))
        self.assertEqual(parse(fake, '["since",1]', "plan")[0], "invalid")
        future = replace(self.count, now="2025/04/01 (Tue) 09:00")
        self.assertEqual(parse(future, '["count",1]', "plan")[0], "invalid")

    def test_separate_numeric_form_preserves_id_checks(self):
        from quantity_format import alternate

        direct = parse(self.count, '["answer",5,1,2]', "direct")
        self.assertEqual(alternate(self.count, '["5",1,2]'), direct)
        self.assertEqual(alternate(self.count, '["answer",5,1,2]'), direct)
        self.assertEqual(alternate(self.count, "[]")[0], "declined")
        for reply in (
            "[5,1,2]",
            '["5"]',
            '["01",1]',
            '["-1",1]',
            '["5",1,1]',
            '["5",true]',
            '["5",3]',
            '["5","1"]',
            '["5",1] more',
        ):
            self.assertEqual(alternate(self.count, reply)[0], "invalid")
        future = replace(self.count, now="2025/04/01 (Tue) 09:00")
        self.assertEqual(alternate(future, '["5",1,2]')[0], "invalid")

    def test_number(self):
        self.assertEqual(
            amounts("I bought two mugs on April 11. I got 12 more."), {2, 12}
        )
        self.assertFalse(amounts("1,500 or 1.2 or -3 or 60% or 5/6 or twenty-one"))

    def test_source(self):
        self.assertEqual(len(self.count.rows), 2)
        for i, s in enumerate(self.count.rows):
            self.assertEqual(s.session, i)
        self.assertEqual(self.count.chat("direct")[1], self.count.chat("plan")[1])
