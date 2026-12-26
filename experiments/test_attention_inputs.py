"""CPU checks for the independent audit of the long experiment's token tape."""

import json
import os
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from attention_evidence import RUNS, input_proof
from attention_inputs import ENTRY, HEADER, PAGE, compare, decode, prefix_record
from cone import Tape
from dense_run import digest, read


class InputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = np.resize(np.array([1, 0, 151935, 65536, 254], dtype="<u4"), PAGE * 2)
        cls.raw = Tape.build([cls.ids]).data

    def test_lossless_and_rebased(self):
        decoded = decode(self.raw, len(self.ids))
        self.assertTrue(np.array_equal(decoded, self.ids))
        for n in (PAGE, 2 * PAGE):
            tape = Tape.build([self.ids[:n]]).data
            self.assertEqual(
                prefix_record(self.raw, decoded, n),
                (len(tape), sha256(self.ids[:n]).hexdigest(), sha256(tape).hexdigest()),
            )
        with self.assertRaises(ValueError):
            prefix_record(self.raw, decoded, PAGE - 1)

    def test_bad_page(self):
        for data in (self.raw[:5], self.raw[:-1], self.raw + b"x"):
            with self.assertRaises(ValueError):
                decode(data, len(self.ids))
        for pos in (HEADER.size, HEADER.size + 8, HEADER.size + 2 * ENTRY.size):
            other = bytearray(self.raw)
            other[pos] ^= 1
            with self.assertRaises(ValueError):
                decode(other, len(self.ids))

    def test_order_and_final_partial_file(self):
        blocks = [self.ids[:17], self.ids[17:], [0]]
        self.assertEqual(compare(self.ids, blocks), 2)
        self.assertEqual(compare(self.ids[:-2], blocks), 2)
        with self.assertRaisesRegex(ValueError, "ended"):
            compare(self.ids, blocks[:1])
        for index in (0, PAGE - 1, PAGE, len(self.ids) - 1):
            wrong = self.ids.copy()
            wrong[index] ^= 1
            with self.assertRaisesRegex(ValueError, "Source mismatch"):
                compare(wrong, blocks)

    def test_published_input(self):
        observed = input_proof(RUNS / "research")["inputs-4194304.time"]
        self.assertEqual(observed["peak_bytes"], 168346248)
        self.assertEqual(observed["real_s"], 10.50)

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires the Qwen tokenizer")
    def test_extension_output_text(self):
        model = Path.home() / "models/Qwen2.5-1.5B"
        vocab = model / "tokenizer.json"
        proof = read(RUNS / "research/inputs-4194304.json")
        self.assertEqual(digest(vocab), proof["tokenizer_sha256"])
        tok = Tokenizer.from_file(str(vocab))
        eos = read(model / "config.json")["eos_token_id"]
        page = (RUNS.parent / "docs/full_reference.md").read_text()
        for n, stops in (
            (1310720, [1]),
            (1572864, [0, 1]),
            (1835008, [0, 1]),
            (2097152, [1]),
        ):
            with self.subTest(prefix=n):
                probe = read(RUNS / f"research/probe-{n}-after.json")
                branches = probe["branches"]
                self.assertEqual(
                    [b["question"] for b in branches if b["scores"][0]["token"] == eos],
                    stops,
                )
                block = page.split(f"### What did Qwen generate after {n:,} tokens?")[1]
                lines = block.split("```text\n")[1].split("\n```")[0].splitlines()
                for branch, line in zip(branches, lines, strict=True):
                    tokens = [
                        tok.decode([s["token"]], skip_special_tokens=False)
                        for s in branch["scores"]
                    ]
                    self.assertTrue(line.endswith(json.dumps(tokens)), line)
