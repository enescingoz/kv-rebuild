"""Validate challenge construction only, without fitting or running a reader."""

import os
import re
import unittest
from collections import Counter
from itertools import chain
from unittest.mock import patch

from tokenizers import Tokenizer

from alias_challenge import _PAIRS, _entries, make_aliases
from changed_events import DISTRACTORS, SUBJECTS
from cone import PAGE
from evidence_cases import _ALIASES, _SUBJECTS
from native import DEFAULT_MODEL
from semantic import comments

from .test_evidence_cases import Bytes


class BlindChallenge(unittest.TestCase):
    def test_fresh_competing_subjects(self):
        topics = dict(chain.from_iterable(_PAIRS))
        self.assertEqual(len(topics), 64)
        self.assertEqual(len(set(topics.values())), 64)
        earlier = set(SUBJECTS) | set(DISTRACTORS)
        for split in ("dev", "test"):
            earlier.update(_ALIASES[split])
            earlier.update(_SUBJECTS[split].split("|"))
        self.assertTrue(earlier.isdisjoint(topics))
        for left, right in _PAIRS:
            self.assertTrue(set(left[0].split()) & set(right[0].split()))

    def check_labels(self, tok, tape, cases):
        raw = tape.read(0, tape.size)
        questions = {q.question: q for q in cases}
        self.assertEqual(len(cases), 64)
        self.assertEqual(len(questions), 64)
        roles = Counter()
        for pair in _PAIRS:
            people = set()
            for topic, phrase in pair:
                forms = {
                    f"Who oversees {phrase}?": "manager",
                    f"Who acts as second in command on {phrase}?": "deputy",
                }
                (question,) = forms.keys() & questions.keys()
                q = questions[question]
                self.assertEqual(q.kind, "paraphrase")
                ((start, stop),) = q.evidence
                self.assertTrue(0 <= start < stop <= len(raw))
                doc = tok.decode(raw[start:stop].tolist())
                self.assertEqual(
                    doc, f"The {forms[question]} for {topic} is {q.answer}."
                )
                self.assertTrue(
                    set(re.findall("[a-z]+", question.lower())).isdisjoint(
                        re.findall("[a-z]+", doc.lower())
                    )
                )
                roles[forms[question]] += 1
                people.add(q.answer)
            self.assertEqual(len(people), 2)
        self.assertEqual(roles, {"manager": 32, "deputy": 32})

    def test_labels_and_reproducibility(self):
        tok = Bytes()
        with patch("paired_aliases.source", return_value=[bytes(2 * PAGE)]):
            small, cases = make_aliases(tok, PAGE)
            self.assertEqual((small, cases), make_aliases(tok, PAGE))
            _, large = make_aliases(tok, 2 * PAGE)
        self.assertEqual(
            [(q.question, q.answer) for q in cases],
            [(q.question, q.answer) for q in large],
        )
        self.check_labels(tok, small, cases)

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Needs local Qwen tokenizer")
    def test_plain_comments(self):
        tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
        tape, cases = make_aliases(tok, PAGE)
        self.check_labels(tok, tape, cases)
        candidates = {(a, b): text for a, b, text in comments(tok, tape)}
        entries, _ = _entries()
        self.assertEqual(len(set(entries)), 512)
        self.assertTrue(set(entries).issubset(candidates.values()))
        self.assertGreater(len(candidates), len(entries))
        for q in cases:
            self.assertIn(q.evidence[0], candidates)
