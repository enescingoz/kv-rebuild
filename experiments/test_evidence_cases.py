"""Independent checks for the journal, using no model weights."""

import os
import re
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from tokenizers import Tokenizer

from cone import PAGE, Tape
from evidence_cases import make_cases, notes
from native import DEFAULT_MODEL


class Bytes:
    def encode(self, text, *, add_special_tokens):
        return SimpleNamespace(ids=list(text.encode()))

    def decode(self, ids):
        return bytes(ids).decode()


class JournalTests(unittest.TestCase):
    def validate(self, tok, tape, cases):
        archive = Tape(tape.data)
        docs = {(a, b): text for a, b, text in notes(tok, archive)}
        self.assertEqual(len(docs), 512)
        self.assertEqual(len(set(docs.values())), 512)
        self.assertEqual(
            Counter(q.kind for q in cases),
            {"paraphrase": 16, "temporal": 16, "multihop": 16},
        )
        self.assertEqual(len({q.question for q in cases}), 48)
        for case in cases:
            q = case.question
            texts = [docs[span] for span in case.evidence]
            if case.kind == "paraphrase":
                (sentence,) = texts
                self.assertTrue(
                    set(re.findall("[a-z]+", q.lower())).isdisjoint(
                        re.findall("[a-z]+", sentence.lower())
                    )
                )
                role = "deputy" if "second" in q else "manager"
                self.assertTrue(sentence.startswith(f"The {role} for "))
                answer = sentence.split(" is ")[1]
            elif case.kind == "temporal":
                a, b, c = [start for start, stop in case.evidence]
                self.assertGreater(min(b - a, c - b), tape.size // 8)
                for text in texts:
                    self.assertIn(text.split("contact for ")[1].split(" became ")[0], q)
                names = [text.split(" became ")[1] for text in texts]
                self.assertEqual(len(set(names)), 3)
                answer = names[1] if "before" in q else names[2]
            else:
                link, location = texts
                team, subject = link.rstrip(".").split(" audits ")
                self.assertIn(subject, q)
                self.assertNotIn(team, q)
                self.assertNotIn(subject, location)
                self.assertNotIn(case.answer, link)
                relation = "held a workshop" if "workshop" in q else "is based"
                self.assertTrue(location.startswith(f"{team} {relation} in "))
                answer = location.split(" in ")[1]
                first, second = case.evidence
                self.assertGreater(abs(first[0] - second[0]), tape.size // 4)
            self.assertEqual(case.answer, answer.rstrip("."))
        return {
            s.split(" for ")[1].split(" is ")[0]
            for s in docs.values()
            if s.startswith("The manager ")
        }

    def test_splits_and_seed(self):
        tok = Bytes()
        with patch("evidence_cases.source", return_value=[bytes(PAGE)]):
            dev = make_cases(tok, PAGE, split="dev")
            test = make_cases(tok, PAGE)
            self.assertEqual(test, make_cases(tok, PAGE))
            self.assertNotEqual(test[0], make_cases(tok, PAGE, seed=3)[0])
        dev_topics = self.validate(tok, *dev)
        test_topics = self.validate(tok, *test)
        self.assertEqual(len(dev_topics), 64)
        self.assertEqual(len(test_topics), 64)
        self.assertTrue(dev_topics.isdisjoint(test_topics))

    def test_cross_page_and_truncated_notes(self):
        header = b"\n# Log: "
        body = b"Team Birch is based in Vienna."
        for pos in (PAGE - 3, PAGE - 15):
            ids = bytes(pos) + header + body + b"\n"
            start = pos + len(header)
            self.assertEqual(
                list(notes(Bytes(), Tape.build([list(ids)]))),
                [(start, start + len(body), body.decode())],
            )
            with self.assertRaises(ValueError):
                list(notes(Bytes(), Tape.build([list(ids[:-1])])))

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires Qwen tokenizer")
    def test_python_background(self):
        tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
        self.validate(tok, *make_cases(tok, PAGE))


if __name__ == "__main__":
    unittest.main()
