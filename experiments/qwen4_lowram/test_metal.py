"""Optional on-device guards for native Metal tie order and masked reductions."""

import unittest

import numpy as np

from .pack import compact_mask

try:
    import mlx.core as mx
except ImportError:
    mx = None


@unittest.skipUnless(mx is not None and mx.metal.is_available(), "requires MLX Metal")
class SelectionTest(unittest.TestCase):
    def test_rank_ties_and_tail(self):
        from .selection import group_topk

        rng = np.random.default_rng(516)
        for w in (513, 16384, 18001, 65537, 250000):
            scores = rng.integers(0, 12, size=(1, 4, w)).astype("<f4")
            scores[0, 0, :] = 1
            scores[0, 1, 1000:] = -np.inf
            x = mx.array(scores)
            top = group_topk(x)
            ref = mx.argpartition(x, kth=-512, axis=-1)[..., -512:]
            np.testing.assert_array_equal(np.asarray(top), np.asarray(ref))
            np.testing.assert_array_equal(
                np.asarray(top), np.argsort(scores, axis=-1, kind="stable")[..., -512:]
            )

    def test_masked_sdpa(self):
        if mx.device_info()["architecture"] != "applegpu_g17g":
            self.skipTest("lane count is specific to this M5")
        rng = np.random.default_rng(127)
        mx.random.seed(801)
        for n in (4096, 16385, 32770, 65539):
            blocks = np.sort(rng.choice(n // 4, 512, replace=False))
            if n % 4:
                blocks = np.append(blocks, n // 4)
            allpos, mask = compact_mask(blocks, n, compact=False)
            dst, visible = compact_mask(blocks, n)
            q = mx.random.normal((1, 16, 1, 256), dtype=mx.bfloat16)
            kv = mx.random.normal((2, 1, 2, len(dst), 256), dtype=mx.bfloat16)

            def run(pos, flags, q=q, kv=kv):
                raw = mx.zeros((2, 1, 2, len(flags), 256), dtype=mx.uint16)
                mx.eval(raw, kv)
                np.asarray(raw)[:, :, :, pos] = np.asarray(kv.view(mx.uint16))
                values = raw.view(mx.bfloat16)
                return mx.fast.scaled_dot_product_attention(
                    q,
                    values[0],
                    values[1],
                    scale=1 / 16,
                    mask=mx.array(flags)[None, None, None],
                )

            ref = run(allpos, mask)
            got = run(dst, visible)
            naive = run(np.arange(len(dst)), np.arange(4096) < len(dst))
            self.assertTrue(
                mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()
            )
            self.assertFalse(mx.array_equal(ref, naive).item())
