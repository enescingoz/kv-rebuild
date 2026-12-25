"""Arbitrary token addresses, leakage checks and branch equivalence."""

import os
import unittest

import mlx.core as mx
import numpy as np

from check_seek import different, state_digest, step
from cone import Tape, carry
from native import State, load_model
from pages import STEP
from rewind import Cursor, Engine, Prefix, QuotedTokens, rewind


class TestRewind(unittest.TestCase):
    def test_causal_reader_never_requests_later_tokens(self):
        class Guard:
            size = 200

            def read(self, a, b):
                if b > 87:
                    raise RuntimeError("Future token requested")
                return np.arange(a, b)

        p = Prefix(Guard(), 87)
        self.assertEqual(p.size, 128)
        np.testing.assert_array_equal(p.read(85, 128), [85, 86] + [0] * 41)
        self.assertEqual(p.read(0, 64)[-1], 63)
        self.assertFalse(p.read(91, 124).any())
        for n in (0, 201, -1, 5.3, True):
            with self.assertRaises(ValueError):
                Prefix(Guard(), n)

    def test_ambiguous_or_missing_anchor_cannot_pick_a_branch(self):
        tape = Tape.build([[1, 7, 1, 7]])
        locator = QuotedTokens(tape)
        engine = Engine(None, tape, locator)
        self.assertIsNone(engine.resume([7]))
        self.assertIsNone(engine.resume([9]))
        self.assertEqual(engine.find([7, 1]), ((1, 3),))
        with self.assertRaises(ValueError):
            Engine(None, Tape.build([[1, 7]]), locator)

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires Qwen weights")
    def test_sequential_cursors_inside_a_block_and_across_evictions(self):
        model, _ = load_model()
        data = np.random.default_rng(20261224).integers(
            0, 150000, size=STEP * 33, dtype="<u4"
        )
        state = State()
        points = {1, 4, 24, 63, 64, 65, 128, 29 * STEP + 1, 32 * STEP - 1}
        for i, ids in enumerate(data.reshape(-1, STEP)):
            h, full = step(model, state, ids)
            for end in sorted(n for n in points if i * STEP < n <= (i + 1) * STEP):
                with self.subTest(end=end):
                    k = end - i * STEP
                    visible = full.gather(np.arange(state.size + k))
                    ref = Cursor(h[:, k - 1 : k, :], visible, end)
                    # Even an archive ending in the middle of the requested
                    # block must be sufficient. Reference used the actual suffix.
                    tape = Tape.build([data[:end]])
                    result = rewind(model, tape, end)
                    self.assertFalse(
                        any(
                            different(
                                (result.hidden, result.cache), (ref.hidden, ref.cache)
                            )
                        )
                    )
                    self.assertEqual(
                        result.signature(model, 2), ref.signature(model, 2)
                    )
                    if end == 63:
                        orig = state_digest(result.cache)
                        c = result.consume(model, [5, 6, 7])
                        self.assertEqual(c.end, 66)
                        self.assertEqual(c.cache.size, 30)
                        self.assertEqual(orig, state_digest(result.cache))
                    mx.eval(result.hidden)
            state = carry(full)
