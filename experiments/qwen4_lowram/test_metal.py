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

    def test_causal_scores_match_independent_singletons(self):
        from .decode_index import dots, ranked

        if (
            mx.__version__ != "0.32.5"
            or mx.device_info()["architecture"] != "applegpu_g17g"
        ):
            self.skipTest("QSA decode scores are specific to M5 on MLX 0.32.5")

        def project(single, history):
            return single @ history.astype(mx.float32).transpose(0, 1, 3, 2)

        mx.random.seed(84302)
        cases = total = 0
        # Widths cover both selection paths, including the group threshold.
        widths = (
            1024,
            1025,
            2049,
            8193,
            16383,
            16384,
            16385,
            32768,
            65539,
            131072,
            131093,
            250001,
            262142,
        )
        for n in widths:
            for ties in (False, True):
                make = mx.ones if ties else mx.random.normal
                k = make((1, 1, n + 2, 128), dtype=mx.bfloat16)
                for residue in range(4):
                    start = 4 * n + residue
                    for rows in range(1, 9):
                        end = start + rows
                        q = make((1, 4, rows, 128), dtype=mx.bfloat16)
                        keys = k[:, :, : end // 4]
                        reference, selected, scores = [], [], []
                        for j in range(rows):
                            single = q[:, :, j : j + 1].astype(mx.float32)

                            row = project(single, keys)
                            reference.append(row)
                            scores.append(mx.sum(mx.maximum(row, 0), axis=1) / 128**0.5)
                            # No scores exist in the oracle for blocks still
                            # incomplete at this row, even when every key ties.
                            visible = project(
                                single, keys[:, :, : (start + j + 1) // 4]
                            )
                            rank = mx.sum(mx.maximum(visible, 0), axis=1) / 128**0.5
                            selected.append(
                                mx.argpartition(rank, kth=-512, axis=-1)[:, :, -512:]
                            )
                        with self.subTest(n=n, ties=ties, residue=residue, rows=rows):
                            for actual, expected in (
                                (dots(q, keys), mx.concatenate(reference, axis=2)),
                                (
                                    dots(q, keys, reduce=True),
                                    mx.concatenate(scores, axis=1),
                                ),
                                (
                                    ranked(q, keys, start),
                                    mx.concatenate(selected, axis=1),
                                ),
                            ):
                                self.assertTrue(
                                    mx.array_equal(
                                        actual.view(mx.uint32), expected.view(mx.uint32)
                                    ).item()
                                )
                        cases += 1
                        total += rows * (end // 4)
        self.assertEqual((cases, total), (832, 269014008))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            ranked(q, keys, start + 4)

    def test_six_bit_projection_matches_each_original_logit(self):
        from mlx import nn

        from .head import paired_logits

        if (
            mx.__version__ != "0.32.5"
            or mx.device_info()["architecture"] != "applegpu_g17g"
        ):
            self.skipTest("Six-bit projection requires M5 with MLX 0.32.5")
        mx.random.seed(93606)
        head = nn.QuantizedLinear(2048, 4096, bias=False, group_size=64, bits=6)
        values = mx.random.normal((4096, 2048), dtype=mx.bfloat16)
        head.weight, head.scales, head.biases = mx.quantize(
            values, group_size=64, bits=6
        )
        mx.eval(head.parameters())
        # Zero, constant, high dynamic range and varying mixed-sign activations.
        shape = (1, 2, 2048)
        noise = mx.random.normal(shape)
        for x in [
            mx.zeros(shape),
            mx.ones(shape),
            mx.where(mx.abs(noise) > 1.5, noise * 64, noise / 1024),
            *(mx.random.normal(shape) * scale for scale in (0.03, 1, 3, 15)),
        ]:
            x = x.astype(mx.bfloat16)
            expected = mx.concatenate([head(x[:, :1]), head(x[:, 1:])], axis=1)
            actual = paired_logits(head, x)
            self.assertTrue(
                mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()
            )
            four = mx.concatenate([x, -x], axis=1)
            logits = mx.concatenate(
                [head(four[:, j : j + 1]) for j in range(4)], axis=1
            )
            actual = paired_logits(head, four)
            self.assertTrue(
                mx.array_equal(actual.view(mx.uint16), logits.view(mx.uint16)).item()
            )
        with self.assertRaises(ValueError):
            paired_logits(head, x[:, :1])
        with self.assertRaises(ValueError):
            paired_logits(head, x.astype(mx.float32))
        head.bits = 4
        with self.assertRaises(ValueError):
            paired_logits(head, x)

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

    def test_joint_attention_matches_separate_causal_masks(self):
        from .gather import joint_layout
        from .reader import attend_panel

        if mx.device_info()["architecture"] != "applegpu_g17g":
            self.skipTest("lane count is specific to this M5")
        rng = np.random.default_rng(3925)
        mx.random.seed(1778)
        for n, rows in (
            (4098, 2),
            (4101, 3),
            (16385, 2),
            (16386, 4),
            (65539, 2),
            (65540, 2),
            (65540, 3),
            (65540, 4),
            (524291, 4),
            (524297, 5),
            (524298, 6),
            (524295, 7),
            (524296, 8),
        ):
            widths = list(range(n - rows + 1, n + 1))
            ids = np.stack(
                [rng.choice(width // 4, 512, replace=False) for width in widths]
            )
            # Completing a block must not expose a later input to an earlier query.
            if n % 4 == 0 and n // 4 - 1 not in ids[-1]:
                ids[-1, -1] = n // 4 - 1
            order, pos, mask = joint_layout(ids.astype(np.int32), n)
            q = mx.random.normal((1, 16, rows, 256), dtype=mx.bfloat16)
            kv = mx.random.normal((2, 1, 2, len(pos), 256), dtype=mx.bfloat16)

            def attend(query, data, dst, flags):
                buf = mx.zeros((2, 1, 2, flags.shape[-1], 256), dtype=mx.uint16)
                mx.eval(buf, data)
                np.asarray(buf)[:, :, :, dst] = np.asarray(data.view(mx.uint16))
                buf = buf.view(mx.bfloat16)
                if query.shape[2] > 1:
                    return attend_panel(query, buf, 1 / 16, mx.array(flags))
                return mx.fast.scaled_dot_product_attention(
                    query,
                    buf[0],
                    buf[1],
                    scale=1 / 16,
                    mask=mx.array(flags)[None, None],
                )

            expected = []
            for j, end in enumerate(widths):
                blocks = np.sort(ids[j])
                if end % 4:
                    blocks = np.append(blocks, end // 4)
                dest, flags = compact_mask(blocks, end)
                indices = (
                    np.searchsorted(order, blocks)[:, None] * 4 + np.arange(4)
                ).ravel()
                data = mx.take(kv, mx.array(indices[: len(dest)]), axis=3)
                expected.append(attend(q[:, :, j : j + 1], data, dest, flags[None]))
            reference = mx.concatenate(expected, axis=2)
            result = attend(q, kv, pos, mask)
            self.assertTrue(
                mx.array_equal(reference.view(mx.uint16), result.view(mx.uint16)).item()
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
