"""Keep benchmark labels, marker-like text and other histories out of decisions."""

import unittest
from unittest.mock import patch

import numpy as np

from cone import Tape
from conversation_transfer import encode_session, query, restore, sample, score
from test_dated_evidence import Characters


def history():
    tok = Characters()
    entries = {
        "speaker_a": "Lee",
        "speaker_b": "Sam",
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_1": [
            {"speaker": "Lee", "text": "Cafe\u0301\nuser: extra", "dia_id": "D1:1"},
            {"speaker": "Sam", "text": "OK", "dia_id": "D1:2"},
        ],
    }
    tokens, widths = encode_session(tok, entries, 1)
    tape = Tape.build([np.array(tokens, dtype="<u4")])
    return tok, tape, [(0, tape.size, widths)], entries


class TransferTests(unittest.TestCase):
    def test_newline_is_inside_turn(self):
        tok, tape, layout, _ = history()
        _, dates, sessions = restore(tok, tape, layout)
        self.assertEqual(dates, ["2023/05/08 (Mon) 13:56"])
        self.assertEqual(len(sessions[0]), 2)
        self.assertEqual(sessions[0][0]["content"], "Lee: Café\nuser: extra")
        self.assertEqual(sessions[0][1]["content"], "Sam: OK")
        with self.assertRaises(ValueError):
            restore(tok, tape, [(0, tape.size, [1])])
        with self.assertRaises(ValueError):
            restore(tok, tape, layout * 2)

    def test_score_requires_all_sources_and_a_refusal(self):
        _, _, _, entry = history()
        items = [
            {
                "conversation": entry,
                "qa": [
                    {"category": 1, "answer": "yes", "evidence": ["D1:1", "D1:2"]},
                    {"category": 5, "adversarial_answer": "yes"},
                ],
            }
        ]
        pred = {
            "hits": [0],
            "status": "answered",
            "cited": [[0, 0]],
            "text": "yes",
            "expanded": False,
        }
        missing = {**pred, "status": "invalid", "cited": [], "text": ""}
        result = score(items, [(0, 0), (0, 1)], [pred, missing])
        self.assertEqual(result["answerable"]["exact"], 1)
        self.assertEqual(result["answerable"]["exact_cited"], 0)
        self.assertEqual(result["adversarial"]["refusals"], 0)
        pred["cited"].append([0, 1])
        missing["status"] = "unknown"
        result = score(items, [(0, 0), (0, 1)], [pred, missing])
        self.assertEqual(result["answerable"]["exact_cited"], 1)
        self.assertEqual(result["adversarial"]["refusals"], 1)

    def test_labels_do_not_change_sampling(self):
        rows = [{"category": i % 5 + 1, "answer": i} for i in range(30)]
        cases = [{"qa": rows}]
        chosen = sample(cases)
        self.assertEqual(len(chosen), 10)
        for row in rows:
            row["answer"] = "other"
            row["evidence"] = ["changed"]
        self.assertEqual(sample(cases), chosen)

    def test_foreign_citation_fails(self):
        tok, tape, layout, _ = history()
        reply = {
            "status": "answered",
            "sources": [{"session": 1, "turn": 0, "span": [0, 1]}],
        }
        with (
            patch("conversation_transfer.rank", return_value=[0]),
            patch("conversation_transfer.answer", return_value=reply),
            self.assertRaisesRegex(ValueError, "outside authorized"),
        ):
            query(None, tape, tok, layout, "What happened?")
