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

    def test_singleton_index_scores(self):
        from .decode_index import dots
        from .selection import group_topk

        if (
            mx.__version__ != "0.32.5"
            or mx.device_info()["architecture"] != "applegpu_g17g"
        ):
            self.skipTest("decode reduction is specific to this M5 backend")
        mx.random.seed(38017)
        for n in (1024, 2049, 16384, 32769, 65537, 131073, 250001, 262144):
            q = mx.random.normal((1, 4, 1, 128), dtype=mx.bfloat16)
            k = mx.random.normal((1, 1, n, 128), dtype=mx.bfloat16)
            native = q.astype(mx.float32) @ k.astype(mx.float32).transpose(0, 1, 3, 2)
            result = dots(q, k)
            with self.subTest(n=n):
                self.assertTrue(
                    mx.array_equal(
                        native.view(mx.uint32), result.view(mx.uint32)
                    ).item()
                )
                a, b = [
                    mx.sum(mx.maximum(x, 0), axis=1) / 128**0.5
                    for x in (native, result)
                ]
                expected = mx.argpartition(a, kth=-512, axis=-1)[..., -512:]
                self.assertTrue(mx.array_equal(expected, group_topk(b)).item())
        with self.assertRaises(ValueError):
            dots(q, k.astype(mx.float32))
        with self.assertRaises(ValueError):
            dots(q[:, :1], k)

    def test_index_audit_detects_wrong_block_and_key(self):
        from types import SimpleNamespace

        from .decode_index import _check

        x = mx.array([3, 2, 7])
        fields = {
            "selected_blocks": x,
            "query_ends": x,
            "complete_counts": x,
            "left_padding": x,
        }
        selected = SimpleNamespace(**fields)
        state = SimpleNamespace(offset=7, index_block_keys=x.astype(mx.bfloat16))
        _check(selected, selected, state, state)
        for key in fields:
            bad = SimpleNamespace(**{**fields, key: x + 1})
            with self.assertRaises(ArithmeticError):
                _check(bad, selected, state, state)
        with self.assertRaises(ArithmeticError):
            _check(
                selected,
                selected,
                state,
                SimpleNamespace(index_block_keys=(x + 1).astype(mx.bfloat16)),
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
