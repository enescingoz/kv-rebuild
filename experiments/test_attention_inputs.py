"""CPU checks for the independent audit of the long experiment's token tape."""

import unittest
from hashlib import sha256

import numpy as np

from attention_evidence import RUNS, input_proof
from attention_inputs import ENTRY, HEADER, PAGE, compare, decode, prefix_record
from cone import Tape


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
