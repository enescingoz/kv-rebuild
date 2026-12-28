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
