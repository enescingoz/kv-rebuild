"""Local checks for archive binding, evidence accounting and query isolation."""

import os
import unittest

import numpy as np
from tokenizers import Tokenizer

from ask_history import judge, matches
from cone import PAGE, Tape
from evidence_cases import Case, make_cases, notes
from native import DEFAULT_MODEL
from semantic import PassageIndex, comments, encode_index, read_passages


def fake_encoder(texts):
    # Top 3 direct matches, 4th unrelated, 5th connected via a named entity.
    x = np.zeros((len(texts), 384), dtype=np.float32)
    x[:, 0] = [1, 0.9, 0.8, 0.71, 0.61][: len(texts)]
    x[:, 1] = np.sqrt(1 - x[:, 0] ** 2)
    return x


class SemanticTest(unittest.TestCase):
    def setUp(self):
        self.docs = [
            (0, 1, "Team Moss audits ports."),
            (1, 2, "Team Plain audits shoes."),
            (2, 3, "Desk lamps are out of stock."),
            (3, 4, "The door is broken."),
            (4, 5, "Team Moss is in Rome."),
        ]
        self.tape = Tape.build([list(range(5))])
        self.data = encode_index(self.tape, iter(self.docs), fake_encoder)

    def test_rank_and_reasoning_require_two_distinct_facts(self):
        index = PassageIndex(self.tape, self.data)
        case = Case("multihop", "Which city handles ports?", "Rome", ((0, 1), (4, 5)))
        result = index.rank(case.question, fake_encoder(["query"])[0], 4)
        self.assertTrue(judge(case, result)["linked"])
        self.assertFalse(judge(case, result)["dense"])
        self.assertEqual(result["bm25"][0], (0, 1))
        self.assertEqual(judge(case, {"partial": [(0, 1), (0, 1)]}), {"partial": False})
        for hits in result.values():
            self.assertEqual(len(set(hits)), 4)

    def test_bound_to_exact_archive(self):
        for data in (self.data[:-1], self.data[:-1] + b"a"):
            with self.assertRaises(ValueError):
                PassageIndex(self.tape, data)
        with self.assertRaises(ValueError):
            PassageIndex(Tape.build([[0, 1, 2, 3, 3]]), self.data)
        with self.assertRaises(ValueError):
            encode_index(self.tape, self.docs[::-1], fake_encoder)

    def test_grading_requires_one_complete_answer(self):
        self.assertTrue(matches(" Rome.\n", "Rome"))
        for guess in ["Rome or Oslo", "Rom", "Rome, Italy", "Unknown", ""]:
            self.assertFalse(matches(guess, "Rome"))

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires Qwen tokenizer")
    def test_unmarked_comments_and_real_decoys(self):
        tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
        normal, cases = make_cases(tok, PAGE, split="dev")
        plain, paired = make_cases(tok, PAGE, split="dev", plain=True)
        self.assertEqual(cases, paired)
        marked = {(a, b): text for a, b, text in notes(tok, normal)}
        candidates = {(a, b): text for a, b, text in comments(tok, plain)}
        self.assertGreater(len(candidates), len(marked))
        self.assertTrue(marked.items() <= candidates.items())
        self.assertEqual(list(notes(tok, plain)), [])
        chosen = paired[0].evidence
        self.assertEqual(
            read_passages(tok, plain, chosen), [marked[x] for x in sorted(chosen)]
        )


class FocusTests(unittest.TestCase):
    def test_timeline_uses_chronology_not_relevance(self):
        from semantic import focus

        spans = [(2, 3), (0, 1), (1, 2)]
        docs = [
            f"On day {i}, the lead for dispatch became {name}."
            for i, name in enumerate(["Ada", "Lee", "Pia"])
        ]
        selected, lines = focus("Who was the lead for dispatch?", spans, docs, None)
        self.assertEqual(selected, sorted(spans))
        self.assertIn("immediately previous", lines[1])
        self.assertIn("Lee", lines[1])
        self.assertIn("latest", lines[2])
        self.assertIn("Pia", lines[2])

    def test_links_and_reranker_keep_offsets(self):
        from semantic import focus

        spans = [(2, 3), (0, 1), (1, 2)]
        docs = [
            "Team Pine moved to London.",
            "Team Elm moved to Paris.",
            "Team Pine builds shelves.",
        ]
        selected, lines = focus("Who builds shelves?", spans, docs, None)
        self.assertEqual(selected, [(0, 1), (2, 3)])
        self.assertEqual(lines, [docs[0], docs[2]])

        def rerank(pairs):
            self.assertEqual([x[1] for x in pairs], [docs[2], docs[0], docs[1]])
            return np.array([-1, 0, 0.5])

        selected, lines = focus("Relocation?", spans, docs, rerank)
        self.assertEqual((selected, lines), ([(1, 2)], [docs[1]]))
