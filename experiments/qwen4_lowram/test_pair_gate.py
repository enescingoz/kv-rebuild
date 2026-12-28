"""The injection projection must see ordinary decoding shapes."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import mlx.core as mx
except ImportError:
    mx = None


@unittest.skipIf(mx is None, "Requires MLX")
class PairGateTest(unittest.TestCase):
    def test_single_gate_and_batched_mix(self):
        from .paired import _hyper, lang

        def identity(x):
            return x

        def gate(x):
            self.assertEqual(x.shape, (1, 1, 4))
            return x[..., :2]

        def linear(fn, x):
            self.assertEqual(x.shape, (1, 2, 4))
            return fn(x)

        layer = SimpleNamespace(
            hc_count=2,
            hidden_size=2,
            hc_norm=identity,
            input_mix_weight_down=identity,
            input_mix_weight_up=identity,
            block_inject_weight=gate,
        )
        h = mx.arange(8).reshape(1, 2, 4)
        with patch.object(
            lang,
            "_qwen4_hyper_pointwise",
            return_value=(identity, lambda x, y: x + y, identity),
        ):
            mixed, skip, weights = _hyper(SimpleNamespace(_linear=linear), layer, h)
        self.assertIs(skip, h)
        self.assertEqual(weights.tolist(), [[[0, 1], [4, 5]]])
        self.assertTrue(mx.array_equal(mixed, h + h).item())


@unittest.skipIf(mx is None, "Requires MLX")
class ResidentRollbackTest(unittest.TestCase):
    def test_reject_across_group_boundary(self):
        from .paired import LAYERS, commit, lang

        for start in (6, 7, 8, 4095, 4096):
            end = start + 2
            kv = mx.arange(end).reshape(1, 1, end, 1)
            pool = mx.arange(end // 4).reshape(1, 1, -1, 1)
            caches = []
            for i in range(40):
                if i in LAYERS:
                    c = lang.QSAKVCache()
                    c.state = (kv, kv, kv[:, 0], mx.arange(end)[None], pool, 4)
                else:
                    c = SimpleNamespace(commit_speculation=lambda n: None)
                caches.append(c)
            commit(caches, start, 1)
            for i in LAYERS:
                c = caches[i]
                self.assertEqual(c.offset, end - 1)
                self.assertEqual(c.index_keys.shape[1], end - 1)
                self.assertEqual(c.index_position_ids.shape[-1], end - 1)
                self.assertEqual(c.index_block_keys.shape[2], (end - 1) // 4)
                self.assertEqual(c.index_block_ratio, 4)

    def test_disk_subclass_trims_only_local_tail(self):
        from .paired import LAYERS, SelectedCache, commit

        caches = []
        for i in range(40):
            if i in LAYERS:
                c = SelectedCache.__new__(SelectedCache)
                c.base = 4096
                c.offset = 4100
                c.keys = c.values = mx.zeros((1, 1, 4, 1))
                c.index_keys = mx.zeros((1, 4, 1))
                c.index_block_keys = mx.zeros((1, 1, 1025, 1))
            else:
                c = SimpleNamespace(commit_speculation=lambda n: None)
            caches.append(c)
        commit(caches, 4098, 1)
        for i in LAYERS:
            self.assertEqual(caches[i].offset, 4099)
            self.assertEqual(caches[i].keys.shape[2], 3)
            self.assertEqual(caches[i].index_block_keys.shape[2], 1024)

    def test_rollback_across_first_sparse_row(self):
        from .paired import LAYERS, commit, lang

        for keep in (1, 3, 4, 5, 8):
            start = 2048
            width = 8
            end = start + width
            kv = mx.arange(end).reshape(1, 1, end, 1)
            pool = mx.arange(end // 4).reshape(1, 1, -1, 1)
            prior = pool[:, :, :135]
            cache = []
            for i in range(40):
                if i in LAYERS:
                    c = lang.QSAKVCache()
                    c.state = (kv, kv, kv[:, 0], mx.arange(end)[None], pool, 4)
                    c._prior_pool = (prior, 4)
                else:
                    c = SimpleNamespace(commit_speculation=lambda _: None)
                cache.append(c)
            commit(cache, start, keep, width=width)
            for i in LAYERS:
                self.assertEqual(cache[i].offset, start + keep)
                expected = 135 if start + keep < 2052 else (start + keep) // 4
                self.assertEqual(cache[i].index_block_keys.shape[2], expected)
                self.assertFalse(hasattr(cache[i], "_prior_pool"))

    def test_all_cuts_crossing_two_groups(self):
        from .paired import LAYERS, SelectedCache, commit

        for width in range(2, 9):
            for keep in range(1, width + 1):
                for start in (4096, 4097, 4098, 4099):
                    calls = []
                    end = start + width
                    caches = []
                    for i in range(40):
                        if i in LAYERS:
                            c = SelectedCache.__new__(SelectedCache)
                            c.base = 4096
                            c.offset = end
                            c.keys = c.values = mx.zeros((1, 1, end - 4096, 1))
                            c.index_keys = mx.zeros((1, end - 4096, 1))
                            c.index_block_keys = mx.zeros((1, 1, end // 4, 1))
                        else:
                            c = SimpleNamespace(commit_speculation=calls.append)
                        caches.append(c)
                    for bad in (0, width + 1):
                        with self.assertRaises(ValueError):
                            commit(caches, start, bad, width=width)
                    commit(caches, start, keep, width=width)
                    self.assertEqual(calls, [keep] * 30)
                    for i in LAYERS:
                        c = caches[i]
                        self.assertEqual(c.offset, start + keep)
                        self.assertEqual(c.keys.shape[2], start + keep - 4096)
                        self.assertEqual(c.values.shape, c.keys.shape)
                        self.assertEqual(c.index_keys.shape[1], c.keys.shape[2])
                        self.assertEqual(
                            c.index_block_keys.shape[2], (start + keep) // 4
                        )


class BlockEvidenceTest(unittest.TestCase):
    def test_layout(self):
        from .block_report import layout

        for n in range(2, 300):
            passes = list(layout(n))
            self.assertTrue(all(2 <= w <= 8 and 1 <= k <= w for w, k in passes))
            self.assertEqual(sum(k for w, k in passes), n)

    def test_references_and_negative_controls(self):
        import json

        from .block_report import REPORT, audit

        report = json.loads(REPORT.read_bytes())
        rows = list(audit(report).values())
        self.assertEqual(sum(r["predictions"] for r in rows), 554)
        self.assertEqual(sum(r["passes"] for r in rows), 158)
        for k in (
            "prediction_sha256",
            "state_hashes_sha256",
            "turn",
            "anchor",
            "predictions",
        ):
            with self.subTest(key=k), self.assertRaises(ValueError):
                audit({**report, "coding": {**report["coding"], k: None}})
        for k, bad in enumerate((3, 2, [1], 0)):
            altered = json.loads(REPORT.read_bytes())
            altered["handover"]["passes"][0][k] = bad
            with self.assertRaises(ValueError):
                audit(altered)
