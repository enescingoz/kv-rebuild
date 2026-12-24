"""Verify sampled interval order and causal isolation in the split verifier."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from dense_archive import ForkLayer
from dense_batch import LayerView
from dense_reference import fingerprint
from packed_archive import PackedArchive, segment_path, write_segment
from packed_draft import intervals, sparse_tensor, verify_step
from test_segmented_dense import block
from unified_head import UnifiedHead


class DraftTests(unittest.TestCase):
    def test_segment_spanning_and_overlapping_sample(self):
        self.assertEqual(intervals(12, 8, 8), [(0, 12)])
        self.assertEqual(intervals(12, 0, 5), [(7, 12)])
        ranges = intervals(12, 2, 7)
        self.assertEqual(ranges, [(0, 2), (5, 12)])
        with self.assertRaises(ValueError):
            intervals(12, -1, 4)
        with tempfile.TemporaryDirectory() as temp:
            segments = []
            root = Path(temp)
            raw = np.arange(2 * 12 * 128, dtype=np.uint16).reshape(2, 12, 128)
            for start in (0, 6):
                files = {}
                for h in (0, 1):
                    for k in ("k", "v"):
                        files[f"{h}{k}"] = write_segment(
                            segment_path(root, start, 0, h, k),
                            raw[h, start : start + 6],
                        )
                segments.append({"start": start, "rows": 6, "layers": [files]})
            with patch("packed_archive.LAYERS", 1):
                store = PackedArchive(root, None, segments)
            result = sparse_tensor(store, 0, "v", ranges)
            result = np.asarray(result.view(mx.uint16))[0]
            expected = np.concatenate([raw[:, :2], raw[:, 5:]], axis=1)
            np.testing.assert_array_equal(result, expected)
            self.assertGreater(store.packed_read, 0)

    def test_changing_proposed_token_cannot_change_earlier_predictions(self):
        mx.random.seed(334)

        def random(n):
            return mx.random.normal((1, n, 1536)).astype(mx.bfloat16)

        def read(layer, h, key, buf):
            buf[:] = bytes(len(buf))

        store = SimpleNamespace(size=128, read_head_into=read)
        scratch = UnifiedHead(160)

        def run(rows):
            states = list(rows)
            c = ForkLayer(LayerView(store, 128), 0, 128)
            verify_step(block(), states, c, store, 0, scratch)
            self.assertEqual(c.offset, 128 + sum(row.shape[1] for row in rows))
            return [fingerprint(x) for x in states]

        first = [random(4), random(1)]
        a = run(first + [random(1)])
        b = run(first + [random(1)])
        self.assertEqual(a[:2], b[:2])
        self.assertNotEqual(a[2], b[2])
