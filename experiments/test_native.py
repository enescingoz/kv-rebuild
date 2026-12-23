"""Core checks use no weights. Set CHECK_MODEL=1 for the BF16 parity tests."""

import os
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from experiment import Probe, blocks, encode
from native import (
    BYTES_PER_POSITION,
    CAP,
    CHUNK,
    LAYERS,
    Rare,
    Recent,
    State,
    Stream,
    forward,
    generate,
    load_model,
    load_state,
    save_state,
)


class SelectionTests(unittest.TestCase):
    def test_never_duplicates_or_exceeds_budget(self):
        rng = np.random.default_rng(9304)
        selector = Rare()
        carry = 0
        for _ in range(1024):
            x = rng.integers(0, 151936, size=CHUNK)
            n = carry + CHUNK
            selected = selector.select(n, x)
            self.assertLessEqual(n * BYTES_PER_POSITION + selector.aux_bytes, CAP)
            self.assertTrue(np.all(np.diff(selected) > 0))
            self.assertGreaterEqual(selected[0], 0)
            self.assertLess(selected[-1], n)
            self.assertEqual(selected[-1], n - 1)
            carry = len(selected)
            self.assertLessEqual(carry, 124)
            self.assertGreater(carry, 104)

    def test_recent_keeps_sinks_and_tail(self):
        selector = Recent()
        positions = np.array([], dtype=np.int64)
        for start in range(0, 1024, CHUNK):
            end = start + CHUNK
            ids = np.arange(start, end)
            full = np.concatenate([positions, ids])
            selected = selector.select(len(full), ids)
            positions = full[selected]
            np.testing.assert_array_equal(positions, np.r_[0:4, end - 124 : end])
            self.assertLessEqual(len(full) * BYTES_PER_POSITION, CAP)
        self.assertEqual(selector.aux_bytes, 0)

    def test_counts_saturate(self):
        selector = Rare()
        for _ in range(515):
            scores = selector.rate([12] * 128)
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(int(selector.counts.max()), 65535)
        self.assertEqual(float(scores[0]), 0)

    def test_boundary(self):
        selector = Rare()
        positions = np.array([], np.int64)
        for offset in range(0, 4096, 128):
            x = np.arange(offset, offset + 128)
            ids = np.where((x >= 504) & (x < 519), x + 1000, 3)
            full = np.concatenate([positions, x])
            positions = full[selector.select(len(full), ids)]
        self.assertTrue(set(range(504, 519)).issubset(positions))

    def test_snapshot_contains_only_kv(self):
        tensor = mx.ones((1, 2, 124, 128), dtype=mx.bfloat16)
        state = State(((tensor, tensor),) * LAYERS, 124)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.safetensors"
            save_state(state, path)
            self.assertEqual(len(mx.load(str(path))), 56)
            self.assertEqual(load_state(path).nbytes, 124 * BYTES_PER_POSITION)
            bad = Path(tmp) / "bad.safetensors"
            mx.save_safetensors(str(bad), {"tokens": mx.arange(12)})
            with self.assertRaises(ValueError):
                load_state(bad)

    def test_rejects_malformed_kv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.safetensors"
            for shape in ((1, 2), (1, 2, 129, 128), (1, 1, 124, 128)):
                tensor = mx.zeros(shape, dtype=mx.bfloat16)
                save_state(State(((tensor, tensor),) * LAYERS, 124), path)
                with self.assertRaises(ValueError):
                    load_state(path)

    def test_refuses_oversized_attention(self):
        with self.assertRaises(ValueError):
            forward(None, State(), [3] * 257)


@unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires local Qwen2.5-1.5B")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.tok = load_model()

    def test_control_placement(self):
        from controls import code_blocks
        from experiment import probes

        rows = probes(8192, 10719, 5)
        streams = []
        for source in (blocks, code_blocks):
            ids = [i for b in source(self.tok, 8192, 10719, rows) for i in b]
            self.assertEqual(len(ids), 8192)
            for r in rows:
                part = encode(self.tok, r.sentence())
                self.assertEqual(ids[r.position : r.position + len(part)], part)
            streams.append(ids)
        self.assertNotEqual(*streams)

    def test_native_before_eviction(self):
        ids = np.arange(300, 556, dtype=np.int32)
        target = self.model(mx.array(ids)[None])
        a, state = forward(self.model, State(), ids[:128])
        b, state = forward(self.model, state, ids[128:])
        self.assertEqual(state.nbytes, 7 * 1024**2)
        self.assertTrue(mx.array_equal(target, mx.concatenate([a, b], axis=1)).item())

    def test_reload_and_isolated_questions(self):
        probe = Probe(311, "Prairie", "654321")
        stream = Stream(self.model, "rare")
        for ids in blocks(self.tok, 1024, 12, [probe]):
            stream.push(ids)
        q = encode(self.tok, probe.prompt())
        first = generate(self.model, stream.state, q, 6)
        generate(
            self.model, stream.state, encode(self.tok, "Can you name a planet?"), 3
        )
        self.assertEqual(first, generate(self.model, stream.state, q, 6))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.safetensors"
            save_state(stream.state, path)
            self.assertEqual(first, generate(self.model, load_state(path), q, 6))


if __name__ == "__main__":
    unittest.main()
