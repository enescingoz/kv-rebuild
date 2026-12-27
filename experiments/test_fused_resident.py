"""Negative controls for proposal rollback, shared buffers and packed KV."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from dense_reference import fingerprint, raw
from experiment import encode
from fused_metal import pair_attention
from fused_resident import FusedReader, propose, verified_count
from grouped_metal import check_backend
from kv_rebuild import PageIndex, Session
from resident_kv import build, pack


class Copies(unittest.TestCase):
    def test_history_and_tail(self):
        index = PageIndex(np.arange(12, dtype=np.int32), None)
        self.assertEqual(propose(index, [1, 2, 3], 10), [4, 5, 6, 7])
        self.assertEqual(propose(index, [1, 2, 3, 2, 3, 2, 3], 5), [2, 3, 2, 3, 2])
        self.assertEqual(propose(index, [2, 3, 4], 0), [])
        self.assertEqual(propose(index, [0, 1, 11], 2), [])

    def test_accept_correction_only(self):
        self.assertEqual(verified_count([1, 2, 3], [1, 8, 3, 4]), 2)
        self.assertEqual(verified_count([1, 2, 3], [1, 2, 3, 4]), 4)
        self.assertEqual(verified_count([1, 2, 3], [1, 2, 3, 4], {2}), 2)
        self.assertEqual(verified_count([], [0]), 1)
        with self.assertRaises(ValueError):
            verified_count([1, 2], [1, 2])


class DirectDecode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            check_backend()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_raw_and_packed_odd_prefix(self):
        rng = np.random.default_rng(4099)

        def sample(s):
            return mx.array(rng.standard_normal(s, dtype=np.float32)).astype(
                mx.bfloat16
            )

        n = 4103
        pair = [sample((1, 2, n, 128)) for _ in range(2)]
        packed = [pack(raw(x)) for x in pair]
        self.assertTrue(all(d[2].shape[0] > 1 for d in packed))
        for w in (1, 3, 6, 16):
            q = sample((w, 12, 128))
            past = 63
            tail = [sample((1, 2, past + w, 128)) for _ in range(2)]
            expect = []
            for i in range(w):
                joined = [
                    mx.concatenate([x, y[:, :, : past + i + 1]], axis=2)
                    for x, y in zip(pair, tail, strict=True)
                ]
                expect.append(
                    mx.fast.scaled_dot_product_attention(
                        q[i][None, :, None, :], *joined, scale=128**-0.5
                    )[0, :, 0]
                )
            control = raw(mx.stack(expect))
            for values in (pair, packed):
                np.testing.assert_array_equal(
                    raw(pair_attention(q, values, tail)), control
                )
            if w > 1:
                poison = [
                    mx.where(mx.arange(past + w)[None, None, :, None] > past, 500, y)
                    for y in tail
                ]
                np.testing.assert_array_equal(
                    raw(pair_attention(q, packed, poison)[0]), control[0]
                )
            with self.assertRaises(ValueError):
                pair_attention(q, packed, [tail[0], tail[1].astype(mx.float16)])
            with self.assertRaises(ValueError):
                pair_attention(q, [packed[0], packed[1][:-1]], tail)

    @unittest.skipUnless(os.environ.get("CHECK_MODEL") == "1", "Needs local Qwen")
    def test_rollback_and_stop(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "session"
            s = Session(mode="stock")
            s.ingest_ids(
                encode(s.tok, "At the last meeting we debated the budget. " * 600)[
                    :4103
                ]
            )
            s.save_session(path)
            prompt = encode(s.tok, "What did we discuss?")
            cache = s.start(prompt, 12)
            ids, hashes = [], []
            for i in range(12):
                z = s.forward(cache, ids[-1:] or prompt)
                ids.append(mx.argmax(z).item())
                hashes.append(fingerprint(z))
            del s, cache
            build(path)
            reader = FusedReader(path, 14)
            emitted = []

            def wrong(index, tail, count):
                i = len(emitted)
                guesses = ids[i : i + count]
                if count:
                    guesses[min(1, count - 1)] = (
                        guesses[min(1, count - 1)] + 1
                    ) % 151936
                return guesses

            with patch("fused_resident.propose", side_effect=wrong):
                actual = reader.generate(
                    prompt, 12, 5, audit=True, on_tokens=emitted.extend
                )
            self.assertEqual(ids, emitted)
            self.assertEqual(actual["logits"], hashes)
            self.assertEqual(actual["rounds"][0][:2], (5, 2))
            self.assertEqual(
                reader.generate(prompt, 12, 0, audit=True)["logits"], hashes
            )
            with patch(
                "fused_resident.propose",
                side_effect=lambda _i, tail, c: ids[
                    len(tail) - len(prompt) : len(tail) - len(prompt) + c
                ],
            ):
                stop = reader.generate(prompt, 12, stop_ids={ids[3]}, audit=True)
            self.assertEqual(stop["ids"], ids[: ids.index(ids[3]) + 1])
            self.assertEqual(
                reader.generate(prompt, 12, stop_ids={ids[0]})["ids"], ids[:1]
            )
            for bad in (([], 1, 0), (prompt, 513, 1), (prompt, 2, 16)):
                with self.assertRaises(ValueError):
                    reader.generate(*bad)
