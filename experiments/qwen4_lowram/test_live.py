"""On-device tests for live session boundaries without model weights."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import mlx.core as mx

    from . import live
except ImportError:
    mx = None


@unittest.skipIf(mx is None, "needs Qwen4 MLX runtime")
class LiveTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def cache(self, n):
        cc = [live.empty_cache(i) for i in range(40)]
        for i, c in enumerate(cc):
            if i in live.LAYERS:
                c.keys = mx.full((1, 2, n, 256), i, dtype=mx.bfloat16)
                c.values = -c.keys
                c.index_keys = mx.zeros((1, n, 128), dtype=mx.bfloat16)
                c.index_position_ids = mx.arange(n)[None]
                c.index_block_keys = mx.zeros((1, 1, n // 4, 128), dtype=mx.bfloat16)
                c.offset = n
            else:
                for j in range(len(c.cache)):
                    c[j] = mx.array([i, j])
        return cc

    def test_small(self):
        self.assertEqual(live.restore(self.root, None)[1:], ([], None, 0))
        live.checkpoint(self.root, None, self.cache(27), list(range(27)), 77, 0)
        cache, tape, pending, slot = live.restore(self.root, None, verify=True)
        self.assertEqual((cache[3].offset, tape, pending), (27, list(range(27)), 77))
        with (self.root / f"live-{slot}.safetensors").open("ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "Damaged"):
            live.restore(self.root, None)

    def test_resident_lazy_pool_snapshot(self):
        cc = self.cache(107)
        for i in live.LAYERS:
            c = cc[i]
            c.index_block_ratio = 4
            c.index_block_keys = mx.full((1, 1, 11, 128), i, dtype=mx.bfloat16)
        cc[3].clear_index_blocks()
        live.checkpoint(self.root, None, cc, list(range(107)), 77, 0)
        restored = live.restore(self.root, None, verify=True)[0]
        self.assertIsNone(restored[3].index_block_keys)
        for i in list(live.LAYERS)[1:]:
            self.assertEqual(restored[i].index_block_ratio, 4)
            self.assertTrue(
                mx.array_equal(
                    restored[i].index_block_keys, cc[i].index_block_keys
                ).item()
            )

    def test_transition(self):
        n = 4099
        live.checkpoint(self.root, None, self.cache(n), list(range(n)), 42, 0)
        cache, tape, pending, slot = live.restore(self.root, None, verify=True)
        self.assertEqual((cache[3].base, cache[3].offset, pending), (4096, n, 42))
        self.assertEqual(cache[3].keys.shape[2], 3)
        for i in live.LAYERS:
            c = cache[i]
            c.update_indexer(mx.zeros((1, 5, 128), dtype=mx.bfloat16), None)
            c.update_and_fetch(
                mx.zeros((1, 2, 5, 256), dtype=mx.bfloat16),
                mx.zeros((1, 2, 5, 256), dtype=mx.bfloat16),
            )
            c.index_block_keys = mx.zeros((1, 1, 1026, 128), dtype=mx.bfloat16)
        with (
            patch.object(live, "save_json", side_effect=OSError("interrupted")),
            self.assertRaisesRegex(OSError, "interrupted"),
        ):
            live.checkpoint(self.root, None, cache, tape + [1] * 5, 88, slot)
        self.assertEqual(live.restore(self.root, None, verify=True)[1], tape)
        live.checkpoint(self.root, None, cache, tape + [1] * 5, 88, slot)
        cc, _, last, _ = live.restore(self.root, None, verify=True)
        self.assertEqual((cc[3].base, cc[3].keys, last), (4104, None, 88))
        with live.path_for(self.root, 3, "kv").open("r+b") as f:
            f.write(b"bad")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            live.restore(self.root, None, verify=True)

    def test_long_message_boundaries(self):
        for n in (2049, 4097, 100000, 300000, live.CAP - 256):
            sent = 0
            while count := live.chunk_size(sent, n - sent):
                self.assertTrue(0 < count <= 2048)
                sent += count
            self.assertLessEqual(16, n - sent)
            self.assertLessEqual(n - sent, 2048)

    def test_message_sources(self):
        text = "Line one\r\n/quit\nLine three Ω"
        path = self.root / "two words.txt"
        path.write_bytes(text.encode())
        with (
            patch.object(live, "questions", return_value=[f"/file {path}", "/paste"]),
            patch.object(live.subprocess, "check_output", return_value=text.encode()),
        ):
            self.assertEqual(list(live.messages(None)), [text, text])
        self.assertEqual(list(live.messages(["/paste"])), ["/paste"])

    def test_benchmark_identity(self):
        step = {"token": 14, "hidden_sha256": "a", "logits_sha256": "b"}
        row = {"steps": [step], "decode_visible_per_s": 5.1}
        first = live.benchmark_result(row, 100259, 4, 6400000000)
        row["decode_visible_per_s"] = 6.1
        second = live.benchmark_result(row, 100259, 12, 6450000000)
        self.assertEqual(first["prediction_sha256"], second["prediction_sha256"])
        for field in step:
            modified = dict(row, steps=[{**step, field: 3}])
            result = live.benchmark_result(modified, 100259, 12, 6450000000)
            self.assertNotEqual(first["prediction_sha256"], result["prediction_sha256"])
