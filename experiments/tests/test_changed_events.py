"""Counterfactual labels, held-out vocabulary, support and placement checks."""

import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np

from changed_events import DISTRACTORS, SUBJECTS, fixture, paired
from cone import PAGE
from evidence_cases import _ALIASES, _MONTHS, _SUBJECTS
from semantic import words


class Bytes:
    def encode(self, text, *, add_special_tokens):
        return SimpleNamespace(ids=list(text.encode()))


class ChangedEventTests(unittest.TestCase):
    def test_new_subjects(self):
        topics = set(SUBJECTS) | set(DISTRACTORS)
        self.assertEqual(len(topics), 64)
        for split in ("dev", "test"):
            self.assertTrue(topics.isdisjoint(_ALIASES[split]))
            self.assertTrue(topics.isdisjoint(_SUBJECTS[split].split("|")))

    def test_unseen_pair_with_fixed_positions_and_edited_facts(self):
        bg = np.zeros(PAGE, dtype="<u4")
        base, qs = fixture(Bytes(), bg, False)
        alt, edits = fixture(Bytes(), bg, True)
        self.assertNotEqual(base.data, alt.data)
        self.assertEqual(len({q.question for q in qs}), 160)
        self.assertEqual(
            Counter(q.kind for q in qs),
            {
                k: 32
                for k in ("temporal", "paraphrase", "reworded", "multihop", "absent")
            },
        )
        for a, b in zip(qs, edits, strict=True):
            self.assertEqual(a.question, b.question)
            self.assertEqual(a.kind, b.kind)
            self.assertEqual([x for x, _ in a.evidence], [x for x, _ in b.evidence])
            if a.kind == "absent":
                self.assertEqual((a.answer, b.answer), ("Unknown", "Unknown"))
                self.assertFalse(a.evidence or b.evidence)
                continue
            self.assertNotEqual(a.answer, b.answer)
            for tape, case in ((base, a), (alt, b)):
                docs = [
                    bytes(tape.read(x, y).tolist()).decode() for x, y in case.evidence
                ]
                if case.kind == "temporal":
                    self.assertEqual(len(docs), 3)
                    months = [
                        _MONTHS.index(doc.split(",")[0].split()[1]) for doc in docs
                    ]
                    self.assertEqual(sorted(months), months)
                    self.assertEqual(max(case.evidence), case.evidence[1])
                    target = docs[-2] if "before" in case.question else docs[-1]
                elif case.kind == "multihop":
                    self.assertEqual(len(docs), 2)
                    self.assertEqual(docs[0].split()[:2], docs[1].split()[:2])
                    self.assertGreater(
                        abs(case.evidence[0][0] - case.evidence[1][0]), PAGE // 4
                    )
                    target = docs[1]
                else:
                    self.assertEqual(len(docs), 1)
                    self.assertFalse(
                        set(words(case.question.lower())) & set(words(docs[0].lower()))
                    )
                    target = docs[0]
                self.assertTrue(target.endswith(" " + case.answer + "."))

    def test_both_requires_pairwise_success(self):
        def item(a, passed):
            return {"answer": a, "kind": "temporal", "passed": passed}

        counts, _ = paired(
            ["a", "b"],
            [item("A", True), item("B", False)],
            [item("B", False), item("C", True)],
        )
        self.assertEqual(
            counts["temporal"], {"n": 2, "original": 1, "changed": 1, "both": 0}
        )
        with self.assertRaises(ValueError):
            paired(["a"], [item("A", True)], [item("A", True)])
