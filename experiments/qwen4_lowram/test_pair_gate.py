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
