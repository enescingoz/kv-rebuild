"""Exercise actual causal masks, packed reads and mid-layer crash recovery."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

import segmented_dense as build
from dense_reference import BLOCK, fingerprint
from packed_archive import PackedArchive, segment_path
from staged_dense import HIDDEN


def same(x):
    return x


def block():
    # Use deterministic projections with the actual Qwen head geometry.
    return SimpleNamespace(
        input_layernorm=same,
        post_attention_layernorm=same,
        mlp=mx.zeros_like,
        self_attn=SimpleNamespace(
            q_proj=same,
            k_proj=lambda x: x[:, :, :256],
            v_proj=lambda x: x[:, :, 256:512],
            o_proj=same,
            scale=128**-0.5,
            rope=lambda x, offset: x,
        ),
    )


def stock(inputs):
    """Two heads together, uncompressed, with exact per-block causal masks."""
    outputs = []
    keys = []
    values = []
    for x in inputs:

        def heads(a, n):
            return a.reshape(1, BLOCK, n, 128).transpose(0, 2, 1, 3)

        q = heads(x, 12)
        keys.append(heads(x[:, :, :256], 2))
        values.append(heads(x[:, :, 256:512], 2))
        result = mx.fast.scaled_dot_product_attention(
            q,
            mx.concatenate(keys, axis=2),
            mx.concatenate(values, axis=2),
            scale=128**-0.5,
            mask="causal",
        )
        outputs.append(x + result.transpose(0, 2, 1, 3).reshape(x.shape))
    mx.eval(outputs)
    return outputs, [fingerprint(mx.concatenate(t, axis=2)) for t in (keys, values)]


class BuildTests(unittest.TestCase):
    def test_budget_forces_checkpoint_before_interval(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(build, "LAYERS", 2),
            patch.object(build, "decoder", return_value=block()),
            patch.object(
                build,
                "embed_all",
                return_value=[mx.zeros((1, BLOCK, HIDDEN), dtype=mx.bfloat16)],
            ),
            patch.object(build, "final_outputs", return_value=({}, 0)) as finish,
        ):
            root = Path(directory)
            state = {"segments": [], "reports": []}
            archive = PackedArchive(root, None, [])
            args = SimpleNamespace(
                directory=root,
                segment=BLOCK,
                model=None,
                reserve_gb=0,
                checkpoint_layers=2,
            )
            inputs = (archive, np.arange(BLOCK), {"identity": {"tokens": 0}})
            with self.assertRaises(ValueError):
                build.next_segment(args, state, *inputs, max_layers=0)
            self.assertIsNone(build.next_segment(args, state, *inputs, max_layers=1))
            finish.assert_not_called()
            saved = json.loads((root / "progress.json").read_bytes())
            self.assertEqual(saved["segments"], [])
            self.assertEqual(len(saved["current"]["layers"]), 1)
            expected = build.digest(build.hidden_file(root, 0, 1))
            self.assertEqual(saved["current"]["results"][0]["hidden_sha256"], expected)
            self.assertIsNotNone(build.next_segment(args, saved, *inputs, max_layers=1))
            self.assertEqual(len(saved["reports"][0]["layers"]), 2)
            self.assertNotIn("current", saved)

    def test_two_segments_and_mid_build_restart(self):
        mx.random.seed(7189)
        inputs = [
            mx.random.normal((1, BLOCK, HIDDEN)).astype(mx.bfloat16) for _ in range(2)
        ]
        first, h1 = stock(inputs)
        final, h2 = stock(first)
        ref = {"identity": {"tokens": 2 * BLOCK}, "layer_sha256": [h1, h2]}
        codes = []

        def collect(path, chunks, at, stock):
            codes.append(fingerprint(chunks[-1]))
            return {}, 1

        calls = []

        def decoder(path, index):
            calls.append(index)
            if calls == [0, 1]:
                raise InterruptedError
            return block()

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(build, "LAYERS", 2),
            patch.object(build, "peak_bytes", side_effect=[111, 222, 333, 444]),
            patch.object(build, "decoder", decoder),
            patch.object(
                build, "embed_all", side_effect=lambda _, ids: [inputs[ids[0] // BLOCK]]
            ),
            patch.object(build, "final_outputs", collect),
        ):
            root = Path(d)
            args = SimpleNamespace(
                directory=root,
                segment=BLOCK,
                model=None,
                reserve_gb=0,
                checkpoint_layers=1,
            )
            ids = np.arange(BLOCK * 2)
            state = {"segments": [], "reports": []}
            archive = PackedArchive(root, None, [])
            with self.assertRaises(InterruptedError):
                build.next_segment(args, state, archive, ids, ref)
            state = json.loads((root / "progress.json").read_bytes())
            self.assertEqual(len(state["current"]["layers"]), 1)
            h = build.hidden_file(root, 0, 1)
            saved = h.read_bytes()
            h.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Corrupt hidden"):
                build.next_segment(args, state, archive, ids, ref)
            h.write_bytes(saved)
            part = segment_path(root, 0, 0, 0, "k")
            good = part.read_bytes()
            part.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Partial layer"):
                build.next_segment(args, state, archive, ids, ref)
            part.write_bytes(good)
            for i in range(2):
                segment = build.next_segment(args, state, archive, ids, ref)
                archive.segments.append(segment)
                archive.size += BLOCK
            self.assertEqual(calls, [0, 1, 1, 0, 1])
            self.assertEqual(codes, [fingerprint(x) for x in final])
            self.assertNotIn("current", state)
            self.assertEqual(state["reports"][-1]["layers"][1]["kv_sha256"], h2)
            self.assertEqual(
                [
                    layer["process_peak_through_checkpoint"]
                    for r in state["reports"]
                    for layer in r["layers"]
                ],
                [111, 222, 333, 444],
            )


if __name__ == "__main__":
    unittest.main()
