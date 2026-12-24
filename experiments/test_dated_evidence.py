"""Citations must point back to the exact archived words in the selected history."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from cone import Tape
from dated_evidence import ask, from_hits, locate, trace


class Characters:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(
            ids=list(map(ord, text)), offsets=[(i, i + 1) for i in range(len(text))]
        )

    def decode(self, ids, skip_special_tokens=False):
        return "".join(map(chr, ids))


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.tok = Characters()
        self.now = "2024/04/10 (Wed) 11:00"
        self.q = "How many days ago did I buy a kayak?"
        self.docs = [
            "2024/04/09 (Tue) 11:00\nuser: I bought a kayak today.\n",
            "2024/04/03 (Wed) 11:00\nuser: I bought a kayak today in Zürich.\n",
            *[
                f"2024/04/0{i} (Sun) 11:00\nassistant: You bought a kayak today.\n"
                for i in (4, 5, 6, 7)
            ],
        ]
        self.tape = Tape.build(
            [np.asarray(self.tok.encode(x).ids, dtype="<u4") for x in self.docs]
        )
        self.spans = []
        n = 0
        for text in self.docs:
            self.spans.append((n, n + len(text)))
            n += len(text)

    def test_scoped_search_and_unicode_source(self):
        search = SimpleNamespace(
            tape=self.tape,
            tokenizer=self.tok,
            index=SimpleNamespace(span=self.spans.__getitem__),
            search=Mock(return_value=({"own": {"fused": [5, 4, 3, 2, 1]}}, {})),
        )
        text, sources = ask(search, 1, 6, self.q, self.now)
        search.search.assert_called_once_with(self.q, {"own": (1, 6)})
        self.assertEqual(text, "7 days")
        (source,) = sources
        self.assertEqual(source.session, 0)
        self.assertIn("Zürich", source.quote)
        self.assertGreaterEqual(source.span[0], self.spans[1][0])
        self.assertEqual(self.tok.decode(self.tape.read(*source.span)), source.quote)
        self.assertEqual(
            self.tok.decode(self.tape.read(*source.header)),
            self.docs[1].splitlines()[0],
        )
        with self.assertRaisesRegex(ValueError, "history"):
            from_hits(
                self.tape, self.tok, self.spans[1:], [5, 4, 3, 2, 1], self.q, self.now
            )

    def test_wrong_speaker_and_ambiguous_citation(self):
        self.assertIsNone(locate(self.docs[-1], "You bought a kayak"))
        doc = self.docs[1]
        evidence = doc.replace("user: ", "User: ")
        item = {
            "start": evidence.index("User: "),
            "end": len(evidence),
            "header": 0,
            "date": "2024-04-03",
        }
        docs = {i: (self.spans[1], doc) for i in (0, 1)}
        self.assertIsNone(trace(self.tape, self.tok, docs, evidence, item))
        del docs[1]
        self.assertIsNone(
            trace(self.tape, self.tok, docs, evidence.replace("kayak", "yacht"), item)
        )
