"""Checks on synthetic arrays and temporary checkpoint files, without weights."""

import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from dense_archive import cache_file
from dense_reference import BLOCK, digest, fingerprint, raw
from staged_dense import (
    CHECKPOINT,
    HIDDEN,
    TILE,
    HiddenRows,
    checkpoint,
    initialize,
    load_rows,
    save_tensor,
)
from value_sharing import duplicates


class LayerStaging(unittest.TestCase):
    def test_hidden_row_scratch_boundary_and_replacement(self):
        with tempfile.TemporaryFile() as f:
            rows = [mx.full((1, BLOCK, HIDDEN), k, dtype=mx.bfloat16) for k in range(3)]
            a = HiddenRows(rows, 2, f)
            self.assertIsNone(rows[0])
            self.assertIsNotNone(rows[2])
            a[1] = a[2] + a[1]
            self.assertEqual([float(v[0, 0, 0].item()) for v in a], [0.0, 3.0, 2.0])
            with self.assertRaises(IndexError):
                _ = a[3]

    def test_value_reuse_requires_every_channel_of_both_heads(self):
        ids = np.array([1, 4, 1, 1, 4])
        values = np.zeros((2, 5, 3), dtype="<u2")
        values[1, 3, 2] = 1
        stats = duplicates(ids, values)
        self.assertEqual(stats["repeated_tokens"], 3)
        self.assertEqual(stats["identical_vectors"], 2)
        self.assertEqual(stats["identical_scalars"], 17)

    def test_head_major_checksum_uses_both_heads_and_only_the_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            x = (
                mx.arange(2 * (TILE + 8) * 4)
                .reshape(1, 2, TILE + 8, 4)
                .astype(mx.bfloat16)
            )
            path = Path(d) / "v"
            full, part = save_tensor(path, x, TILE)
            self.assertEqual(full, fingerprint(x))
            self.assertEqual(part, fingerprint(x[:, :, :TILE, :]))
            self.assertEqual(path.stat().st_size, x.nbytes)

    def test_reopen_validates_input_and_saved_tensors(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "stage"
            state = initialize(root, {"tokens": BLOCK}, "x", False)
            with self.assertRaises(FileExistsError):
                initialize(root, {"tokens": BLOCK}, "x", False)
            with self.assertRaises(ValueError):
                initialize(root, {"tokens": BLOCK}, "y", True)
            for i in range(CHECKPOINT):
                paths = [cache_file(root, i, k) for k in ("k", "v")]
                for path in paths:
                    path.write_bytes(bytes([i]))
                state["layers"].append({"kv_sha256": list(map(digest, paths))})
            x = mx.arange(BLOCK * HIDDEN).reshape(1, BLOCK, HIDDEN).astype(mx.bfloat16)
            checkpoint(root, state, [x])
            valid = initialize(root, {"tokens": BLOCK}, "x", True)
            self.assertEqual(len(valid["layers"]), CHECKPOINT)
            path = root / f"stage-{CHECKPOINT}.bf16"
            np.testing.assert_array_equal(raw(x), raw(load_rows(path, BLOCK)[0]))
            path.write_bytes(b"")
            with self.assertRaises(ValueError):
                initialize(root, {"tokens": BLOCK}, "x", True)
