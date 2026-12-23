"""Shape, causality and BF16 checks for layer-major replay."""

import os
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

import wavefront as wf
from check_seek import different
from cone import PAGE, Tape, seek
from native import LAYERS, SINK, load_model
from pages import STEP, TAIL


class Wavefront(unittest.TestCase):
    def test_each_row_uses_only_sink_previous_tail_and_own_block(self):
        blocks = 5
        ids = np.arange(blocks * STEP).reshape(blocks, STEP, 1)
        inputs = mx.split(mx.array(ids), blocks)
        sink = mx.full((1, 2, SINK, 128), -1, dtype=mx.int32)
        seen = []

        def project(x):
            seen.append(x.shape)
            return mx.broadcast_to(x, (1, STEP, 256))

        output = np.asarray(wf._join(project, inputs, sink))
        self.assertEqual(seen, [(1, STEP, 1)] * blocks)
        self.assertEqual(output.shape, (blocks - 1, 2, SINK + TAIL + STEP, 128))
        for i, row in enumerate(output):
            boundary = (i + 1) * STEP
            expected = np.r_[
                np.full(SINK, -1), np.arange(boundary - TAIL, boundary + STEP)
            ]
            self.assertTrue(np.all(row == expected[None, :, None]))

    def test_prefix_and_incomplete_block(self):
        tape = Tape.build([np.arange((LAYERS + 1) * STEP + 1)])
        with patch.object(wf, "seek") as direct:
            for block in (0, np.int64(LAYERS)):
                self.assertIs(wf.wavefront(None, tape, block), direct.return_value)
            self.assertEqual(direct.call_count, 2)
            for invalid in (-1, LAYERS + 1, 3.1, False):
                with (
                    self.subTest(block=invalid),
                    self.assertRaises((TypeError, IndexError)),
                ):
                    wf.wavefront(None, tape, invalid)
            self.assertEqual(direct.call_count, 2)

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires Qwen weights")
    def test_exact_after_prefix_and_across_archive_page(self):
        model, _ = load_model()
        ids = np.random.default_rng(2501).integers(0, 150000, size=PAGE + STEP)
        tape = Tape.build([ids])
        for b in (LAYERS + 1, PAGE // STEP):
            with self.subTest(block=b):
                actual = wf.wavefront(model, tape, b)
                expected = seek(model, tape, b)
                self.assertFalse(any(different(actual, expected)))
                queued = seek(model, tape, b, async_submit=True)
                self.assertFalse(any(different(queued, expected)))
