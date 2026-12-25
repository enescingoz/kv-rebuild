"""Isolating a positional offset never gives a decoder access to earlier tokens."""

import unittest
from types import SimpleNamespace

from offset_control import BIN, BLOCK, CONTEXT, OffsetOnly, sample


class OffsetTests(unittest.TestCase):
    def test_no_prefix_or_padding(self):
        x = SimpleNamespace(shape=(1, 2, BLOCK, 128))
        y = SimpleNamespace(shape=(1, 2, BLOCK, 128))
        for p in (0, 4194304 - BLOCK):
            cache = OffsetOnly(p)
            k, v = cache.update_and_fetch(x, y)
            self.assertIs(k, x)
            self.assertIs(v, y)
            self.assertEqual(cache.offset, p)
        with self.assertRaises(ValueError):
            OffsetOnly(-1).update_and_fetch(x, y)
        with self.assertRaises(ValueError):
            OffsetOnly(0).update_and_fetch(x, SimpleNamespace(shape=(1, 2, 10, 128)))

    def test_equal_spacing_and_correct_denominator(self):
        report = {
            "head_device": "cpu",
            "identity": {"tokens": 2 * CONTEXT},
            "scores": [
                {"offset": i, "within_block": BLOCK - 1}
                for i in range(0, 2 * CONTEXT, BLOCK)
            ],
        }
        self.assertEqual(
            [r["offset"] + BLOCK for r in sample(report)],
            list(range(BIN, 2 * CONTEXT + 1, BIN)),
        )
        report["scores"][0]["within_block"] = BLOCK
        with self.assertRaises(ValueError):
            sample(report)
        report["scores"].pop(0)
        with self.assertRaises(ValueError):
            sample(report)
