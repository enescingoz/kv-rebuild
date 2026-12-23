"""Validate exact multi-seek planning, work counts and optional model parity."""

import os
import unittest
from unittest.mock import patch

import numpy as np

import seek_many as many
from check_seek import different
from cone import Tape, seek
from native import LAYERS, load_model
from pages import STEP


class MultiSeek(unittest.TestCase):
    def setUp(self):
        self.tape = Tape.build([np.repeat(np.arange(70), STEP), [1]])

    def test_unsorted_duplicates_and_empty_requests(self):
        self.assertEqual(list(many.seek_many(None, self.tape, [])), [])
        moves = many.plan(self.tape, iter([69, 0, 0, np.int64(28), 57, 69]))
        self.assertEqual(
            [(m.block, m.gap) for m in moves], [(0, 0), (28, 28), (57, 0), (69, 12)]
        )

    def test_validate_before_running_the_first_seek(self):
        with patch.object(many, "seek") as call:
            for b in (-1, 70, True, 4.5, "3"):
                with self.subTest(b=b), self.assertRaises((TypeError, IndexError)):
                    next(many.seek_many(None, self.tape, [0, b]))
            call.assert_not_called()

    def test_frontier_grows_only_across_overlapping_blocks(self):
        for gap in range(1, LAYERS + 2):
            with (
                self.subTest(gap=gap),
                patch.object(many, "seek", return_value=(None, None)) as solo,
                patch.object(many, "carry") as keep,
                patch.object(many, "_frontier") as frontier,
                patch.object(many, "step", return_value=(None, None)) as full,
            ):
                blocks = [29, 29 + gap]
                output = list(many.seek_many(None, self.tape, blocks))
                self.assertEqual([b for b, _ in output], blocks)
                if gap > LAYERS:
                    self.assertEqual(solo.call_count, 2)
                    keep.assert_not_called()
                    full.assert_not_called()
                    frontier.assert_not_called()
                    continue
                self.assertEqual(solo.call_count, 1)
                self.assertEqual(keep.call_count, 1)
                calls = frontier.call_args_list
                self.assertEqual(len(calls), gap - 1)
                for i, call in enumerate(calls, 1):
                    ids, depth = call.args[-2:]
                    self.assertTrue(np.all(ids == 29 + i))
                    self.assertEqual(depth, LAYERS + 1 - (gap - i))
                self.assertTrue(np.all(full.call_args.args[-1] == blocks[-1]))

    def test_work_distinguishes_prefix_projection_and_full_layers(self):
        # Two prefix blocks, a far seek, then one partial predecessor and a target.
        moves = many.plan(self.tape, [1, 30, 32])
        self.assertEqual(
            many.work(moves),
            {
                "seeks": 2,
                "positions": (2 + 30 + 2) * STEP,
                "full_block_layers": 2 * 28 + 434 + 27 + 28,
                "kv_only_block_layers": 29,
            },
        )

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires Qwen weights")
    def test_bf16_parity_at_overlap_boundary(self):
        model, _ = load_model()
        ids = np.random.default_rng(2701).integers(0, 100000, size=88 * STEP)
        tape = Tape.build([ids])
        blocks = [58, 0, 3, 87, 1, 30, 58]
        seen = []
        for b, pair in many.seek_many(model, tape, blocks):
            seen.append(b)
            with self.subTest(block=b):
                self.assertFalse(any(different(pair, seek(model, tape, b))))
        self.assertEqual(seen, [0, 1, 3, 30, 58, 87])
