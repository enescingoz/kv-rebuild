import unittest

from marked_turns import compare, marked_case
from test_time_trial import example
from time_trial import row_hash


class MarkedTests(unittest.TestCase):
    def test_only_marked_text_reaches_the_reader(self):
        row = example()
        row["haystack_sessions"][2].append({"role": "user", "content": "Decoy"})
        row["haystack_session_ids"][5] = "s3"
        status, case = marked_case(row)
        self.assertEqual(status, "complete")
        self.assertEqual(case["hits"], [2])
        self.assertEqual(len(case["records"]), 1)
        msg = case["records"][0]
        self.assertEqual(set(msg), {"session", "turn", "date", "role", "text"})
        self.assertEqual(msg["text"], row["haystack_sessions"][2][0]["content"])
        row["answer"] = "A changed reference"
        self.assertEqual(marked_case(row), (status, case))
        row["haystack_session_ids"][5] = "s2"
        with self.assertRaises(ValueError):
            marked_case(row)

    def test_required_history_and_annotation_checks(self):
        row = example()
        for label, ids in (("late", ["s2", "s1"]), ("incomplete", ["s0", "s2"])):
            self.assertEqual(
                marked_case({**row, "answer_session_ids": ids}), (label, None)
            )
        self.assertEqual(
            marked_case({**row, "question_id": "x_abs"}), ("missing", None)
        )
        row["haystack_sessions"][0][0]["has_answer"] = True
        row["answer_session_ids"] = ["s2", "s0"]
        self.assertEqual(marked_case(row)[1]["hits"], [0, 2])

    def test_compare_rejects_mutated_selection(self):
        row = {**example(), "question_type": "single-session-user"}
        case = marked_case(row)[1]
        target = ("marked", 0, case)
        pred = {
            "indices": [0],
            "text": "purple",
            "status": "answered",
            "retried": False,
            "row_hash": row_hash(target),
        }
        prior = {"indices": [], "text": "", "status": "unknown", "retried": False}
        original = ("restricted", 0, case)
        saved = compare([row], [target], [pred], [original], [prior])
        self.assertEqual(saved["total"]["exact_gained"], 1)
        self.assertEqual(saved["shown"]["exact_marked_gained"], 1)
        case["question"] = "Changed"
        with self.assertRaises(ValueError):
            compare([row], [target], [pred], [original], [prior])
