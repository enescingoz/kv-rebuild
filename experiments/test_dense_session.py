"""Independent stock-cache comparisons at arbitrary offsets in a private dense tape."""

import os
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache

from cone import Tape
from dense_archive import DenseArchive
from dense_reference import BLOCK, CONTEXT, measure
from dense_session import branch, build, describe
from native import DEFAULT_MODEL, load_model


def stock(model, ids, end, suffix, count):
    caches = [KVCache() for _ in model.layers]

    def call(tokens):
        hidden = model(mx.array(tokens, dtype=mx.int32)[None], cache=caches)
        mx.eval(hidden, [c.state for c in caches])
        return measure(model, hidden)

    for part in range(0, end, BLOCK):
        record = call(ids[part : min(end, part + BLOCK)])
    if suffix:
        record = call(suffix)
    scores = [record]
    for _ in range(count - 1):
        scores.append(call([scores[-1]["token"]]))
    return scores


class Session(unittest.TestCase):
    def test_refuse_overflow_before_loading_or_advancing(self):
        class TooLong:
            size = CONTEXT + 1

        with self.assertRaises(ValueError):
            describe(None, TooLong())
        with self.assertRaises(ValueError):
            branch(None, TooLong(), TooLong(), CONTEXT, [22, 44], 1)

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires Qwen weights")
    def test_branches_with_partial_blocks_match_stock(self):
        model, _ = load_model()
        ids = np.random.default_rng(145).integers(0, 140000, size=1167, dtype="<u4")
        tape = Tape.build([ids])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cache"
            written = build(model, DEFAULT_MODEL, tape, path)
            self.assertEqual(written["blocks"], 3)
            archive = DenseArchive(path, describe(DEFAULT_MODEL, tape))
            for end in (1, 178, 512, 519, 1024, 1167):
                for tokens in ([], [123, 136, 352, 867]):
                    with self.subTest(end=end, question=len(tokens)):
                        result = branch(model, tape, archive, end, tokens, 3)
                        self.assertEqual(
                            result["scores"], stock(model, ids, end, tokens, 3)
                        )
                        self.assertLessEqual(
                            result["original_positions_replayed"], BLOCK
                        )
                        if end == tape.size and not tokens:
                            self.assertEqual(written["last"], result["scores"][0])
            info = describe(DEFAULT_MODEL, tape)
            info["tape_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                DenseArchive(path, info)
