"""Verify next-token alignment, fixed test blocks and exclusion of the last logit."""

import math
import unittest
from types import SimpleNamespace

import mlx.core as mx

from position_quality import metrics, plan


class PositionTests(unittest.TestCase):
    def test_one_step_shift_across_tiles(self):
        ids = [i % 2 for i in range(69)]
        with mx.stream(mx.cpu):
            scores = mx.array([[[v, 1 - v] for v in ids]], dtype=mx.float32)
            row = metrics(lambda x: x, scores, ids)
            self.assertEqual((row["correct"], row["targets"]), (68, 68))
            self.assertAlmostEqual(row["mean_nll"], math.log1p(math.exp(-1)), places=6)
            reverse = metrics(lambda x: -x, scores, ids)
            self.assertEqual(reverse["correct"], 0)
            self.assertAlmostEqual(reverse["mean_nll"], 1 + row["mean_nll"], places=6)
            with self.assertRaises(ValueError):
                metrics(lambda x: x, scores, ids[:-1])

    def test_same_unseen_inputs_with_no_overlap(self):
        tape = SimpleNamespace(size=4096)
        cases = plan(tape, [1024, 2048], [2048, 3584])
        self.assertEqual(cases[:2], [(512, 512, "original"), (1536, 1536, "original")])
        self.assertEqual(
            cases[2:], [(p, j, "held_out") for j in (2048, 3584) for p in (1024, 2048)]
        )
        for ends, offsets in [
            ([2048, 1024], [2048]),
            ([1024], [512]),
            ([1024], [1300, 1350]),
            ([1024], []),
            ([1024], [3585]),
            ([1024, 1024], [2048]),
        ]:
            with self.assertRaises(ValueError):
                plan(tape, ends, offsets)
