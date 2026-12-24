"""Approximate cache selection must never determine the verified answer."""

import unittest
from types import SimpleNamespace

import mlx.core as mx

from guided_draft import advance, select


class GuidedTests(unittest.TestCase):
    def test_copied_rows_in_position_order(self):
        with mx.stream(mx.cpu):
            keys = mx.array([[1, 2], [5, 6], [11, 10], [0, 7]], dtype=mx.bfloat16)
            values = keys + 1
            source = SimpleNamespace(
                available=4,
                arrays=[x[None, None].view(mx.uint16) for x in (keys, values)],
            )
            q = mx.array([[[[0, 1], [1, 0]]] * 6], dtype=mx.bfloat16)
            k, v = select(source, q, 4, 2)
            self.assertEqual(k.tolist(), [[5, 6], [11, 10]])
            self.assertEqual(v.tolist(), [[6, 7], [12, 11]])
            for a in source.arrays:
                buf = memoryview(a).cast("B")
                buf[:] = bytes(len(buf))
            self.assertEqual(v.tolist(), [[6, 7], [12, 11]])
            with self.assertRaises(ValueError):
                select(source, q, 4, 5)

    def test_discard_every_dependent_state(self):
        with mx.stream(mx.cpu):
            for guesses, keep in (([42, 11], 1), ([7, 42], 2), ([7, 11], 3)):
                rows = mx.arange(8).reshape(1, 1, 8, 1)
                c = SimpleNamespace(offset=108, prefix=100, tail=(rows, rows))
                scores = [{"token": x} for x in (7, 11, 99)]
                result = advance([c], 5, scores, guesses)
                self.assertEqual(result, scores[:keep])
                self.assertEqual(c.offset, 105 + keep)
                self.assertEqual(c.tail[0].shape[2], 5 + keep)
                self.assertEqual(c.tail[1].reshape(-1).tolist(), list(range(5 + keep)))
                with self.assertRaises(ValueError):
                    advance([c], 1, scores, guesses)
