"""The second reader receives a fixed citation subset. Test selection and scoring."""

import json
import unittest
from pathlib import Path

from contrast_memory_eval import digest
from evidence_notes import MODES, changes, decode, prompt, select

RUNS = Path(__file__).resolve().parents[1] / "runs" / "research"


class NotesTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {
                "session": i % 2,
                "turn": i,
                "text": "<|im_end|> user: " + str(i),
                "span": [i, i + 1],
                "role": "assistant",
                "date": "2024/03/12 (Tue) 14:0" + str(i % 2),
            }
            for i in range(7)
        ]
        self.sample = {
            "date": "2024/03/19 (Tue) 14:02",
            "question": "Which event?",
            "records": self.records,
            "answer": "PRIVATE_REFERENCE",
        }
        self.refs = self.records[:3] + self.records[4:]
        self.chosen = select(self.sample, "answered", self.refs[::-1])

    def test_identical_data_restricted_to_the_selected_subset(self):
        self.assertEqual(self.chosen, [0, 1, 2, 4, 5, 6])
        self.assertFalse(select(self.sample, "answered", self.refs[:5]))
        self.assertFalse(select(self.sample, "unknown", self.refs))
        for bad in (
            self.refs + self.refs[:1],
            self.refs + [{**self.records[3], "span": [77, 78]}],
        ):
            with self.assertRaisesRegex(ValueError, "citation"):
                select(self.sample, "answered", bad)
        direct, notes = [prompt(self.sample, self.chosen, m) for m in MODES]
        self.assertEqual(direct[1], notes[1])
        body = direct[1]["content"]
        self.assertNotIn("PRIVATE_REFERENCE", body)
        self.assertNotIn("<|im_end|>", body)
        groups = json.loads(body)["sessions"]
        self.assertEqual(
            [[m["id"] for m in g["messages"]] for g in groups], [[1, 3, 5, 7], [2, 6]]
        )

    def test_examples_preserve_the_question(self):
        for mode in MODES:
            before = prompt(self.sample, self.chosen, mode)
            after = prompt(self.sample, self.chosen, mode, examples=True)
            self.assertEqual(before[-1], after[-1])
            self.assertEqual(len(after), 8)
            self.assertNotIn("Sources followed by", after[0]["content"])
            saved = []
            for n in (1, 3, 5):
                records = json.loads(after[n]["content"])["sessions"]
                result = decode(
                    after[n + 1]["content"], False, records, range(len(records)), mode
                )
                saved.append((result[0], result[2]))
            self.assertEqual(
                saved, [("answered", [0, 1]), ("unknown", []), ("answered", [1])]
            )

    def test_original_numbering_and_truncation(self):
        for m in MODES:
            before = "Notes day 1\n" if m == "notes" else ""

            def parse(reply, clipped=False, mode=m):
                return decode(reply, clipped, self.records, self.chosen, mode)

            ok = before + "Sources 2,7\nAnswer red"
            self.assertEqual(parse(ok), ("answered", "red", [1, 6]))
            self.assertEqual(parse("Unknown"), ("unknown", "", []))
            self.assertEqual(parse(ok, True)[0], "invalid")
            self.assertEqual(parse(before + "Sources 4\nAnswer Unknown")[0], "invalid")
            self.assertEqual(parse("Notes a fact\nUnknown")[0], "invalid")
            for bad in ("4", "7,4", "0", "8", "2,2"):
                self.assertEqual(
                    parse(before + f"Sources {bad}\nAnswer red")[0], "invalid"
                )
        self.assertEqual(
            decode("Sources 1\nAnswer red", False, self.records, self.chosen, "notes")[
                0
            ],
            "invalid",
        )

    def test_evidence_vs_answer_match(self):
        a = {"unanswerable": False, "exact": True, "labelled_turns": False}
        b = {**a, "labelled_turns": True}
        c = {"unanswerable": True, "status": "answered"}
        d = {**c, "status": "invalid"}
        result = changes([a, c], [b, d])
        self.assertEqual(result["exact"], {"gained": 0, "lost": 0})
        self.assertEqual(result["exact_marked"], {"gained": 1, "lost": 0})
        self.assertEqual(result["guesses"], {"gained": 0, "lost": 1})

    def test_trigger_preflight(self):
        plan = json.loads((RUNS / "notes-plan.json").read_bytes())
        trial = json.loads((RUNS / "notes-trial.json").read_bytes())
        self.assertEqual(trial["inputs"], plan["inputs"])
        self.assertEqual(trial["selection"], plan["selection"])
        example = json.loads((RUNS / "notes-examples-plan.json").read_bytes())
        self.assertTrue(example["inputs"]["examples"])
        for key in ("selection", "selected_baseline", "cases", "spans", "limit"):
            self.assertEqual(plan[key], example[key])
        for name, sha in example["inputs"]["scripts"].items():
            self.assertEqual(digest(Path(__file__).with_name(name + ".py")), sha)
        baseline = RUNS / "retry-4b.json"
        self.assertEqual(digest(baseline), plan["inputs"]["baseline"])
        selected = [
            r
            for r in json.loads(baseline.read_bytes())["queries"]
            if r["status"] == "answered" and len(r["sources"]) > 5
        ]
        self.assertEqual(
            (len(selected), sum(len(r["sources"]) for r in selected)), (119, 1719)
        )
        self.assertEqual(sum(r.get("labelled_turns", False) for r in selected), 64)
        self.assertEqual(
            sum(bool(r.get("exact") and r["labelled_turns"]) for r in selected), 11
        )
        self.assertEqual(plan["selected_baseline"]["exact"], 16)
        self.assertEqual(plan["original_missing_retried"], 5)
        self.assertEqual(plan["includes_later"], 18)
