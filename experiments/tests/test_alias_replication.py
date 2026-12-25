"""Check source spans and independence without running any retrieval system."""

import json
import os
import re
import unittest
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import chain
from unittest.mock import patch

from tokenizers import Tokenizer

import alias_challenge
from alias_replication import _DRAW, _PAIRS, make_aliases
from changed_events import DISTRACTORS, SUBJECTS
from check_seek import SEED
from cone import PAGE
from evidence_cases import _ALIASES, _SUBJECTS
from native import DEFAULT_MODEL
from paired_aliases import entries_for
from semantic import comments

from .test_evidence_cases import Bytes


class ReplicationTests(unittest.TestCase):
    def test_prior_format_identical(self):
        tok = Bytes()
        # Recorded using the original single-set generator before consolidation.
        with patch("paired_aliases.source", return_value=[bytes(PAGE)]):
            tape, cases = alias_challenge.make_aliases(tok, PAGE)
        encoded = json.dumps([asdict(c) for c in cases], sort_keys=True).encode()
        self.assertEqual(
            sha256(tape.read(0, tape.size).tobytes()).hexdigest(),
            "2159bdb7d59409a78f629b6b11b9b264a73cbe4d0e86a29f38c2473572822ba0",
        )
        self.assertEqual(
            sha256(encoded).hexdigest(),
            "43806d8727e17ae5108a80b944b5a5ef1d6ebad2218443af3aadf6f1068533de",
        )

    def test_contrasts_are_distinct_from_all_prior_splits(self):
        earlier = set(SUBJECTS) | set(DISTRACTORS)
        for split in ("dev", "test"):
            earlier.update(_ALIASES[split])
            earlier.update(_SUBJECTS[split].split("|"))
        earlier.update(dict(chain.from_iterable(alias_challenge._PAIRS)))
        topics = dict(chain.from_iterable(_PAIRS))
        self.assertEqual(len(topics), 64)
        self.assertEqual(len(set(topics.values())), 64)
        self.assertTrue(earlier.isdisjoint(topics))
        self.assertNotEqual(_DRAW, SEED + 708)
        for left, right in _PAIRS:
            self.assertTrue(set(left[0].split()) & set(right[0].split()))

    def check_labels(self, tok, tape, cases):
        raw = tape.read(0, tape.size)
        expected = dict(chain.from_iterable(_PAIRS))
        roles = Counter()
        found = {}
        self.assertEqual(len(cases), 64)
        for q in cases:
            ((start, stop),) = q.evidence
            self.assertTrue(0 <= start < stop <= len(raw))
            doc = tok.decode(raw[start:stop].tolist())
            match = re.fullmatch(r"The (manager|deputy) for (.+) is (\w+)\.", doc)
            self.assertIsNotNone(match)
            role, topic, name = match.groups()
            self.assertEqual(q.answer, name)
            self.assertEqual(q.kind, "paraphrase")
            self.assertTrue(
                set(re.findall("[a-z]+", q.question.lower())).isdisjoint(
                    re.findall("[a-z]+", doc.lower())
                )
            )
            lead = (
                "Who oversees"
                if role == "manager"
                else "Who acts as second in command on"
            )
            self.assertEqual(q.question, f"{lead} {expected[topic]}?")
            roles[role] += 1
            found[topic] = name
        self.assertEqual(roles, {"manager": 32, "deputy": 32})
        self.assertEqual(found.keys(), expected.keys())
        for left, right in _PAIRS:
            self.assertNotEqual(found[left[0]], found[right[0]])

    def test_reproducible_labels(self):
        tok = Bytes()
        with patch("paired_aliases.source", return_value=[bytes(PAGE)]):
            tape, cases = make_aliases(tok, PAGE)
            self.assertEqual((tape, cases), make_aliases(tok, PAGE))
        self.check_labels(tok, tape, cases)

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Needs local Qwen tokenizer")
    def test_every_record_in_plain_comments(self):
        tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
        tape, cases = make_aliases(tok, PAGE)
        self.check_labels(tok, tape, cases)
        docs = {(a, b): line for a, b, line in comments(tok, tape)}
        entries, _ = entries_for(_PAIRS, _DRAW)
        self.assertEqual(len(set(entries)), 512)
        self.assertTrue(set(entries).issubset(docs.values()))
        self.assertTrue(all(q.evidence[0] in docs for q in cases))
