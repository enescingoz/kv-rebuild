"""Live proposal selection, causal isolation and wide exact verifier control."""

import unittest

import mlx.core as mx
import numpy as np

from dense_reference import raw
from grouped_metal import check_backend
from grouped_verify import paths
from live_kv import LiveRows, combine_bias, salient, used_rows
from segment_metal import feed_tiles


class LiveSelection(unittest.TestCase):
    def test_account_only_refreshes_that_feed_proposals(self):
        data = [{"outside_base": x} for x in (7, 11, 13)]
        rounds = [{"nodes": [1, 2]}, {"nodes": [1, 2, 3]}, {"nodes": [1]}]
        self.assertEqual(used_rows(data, rounds), 7)
        self.assertEqual(used_rows(data[:1], rounds[:1]), 0)
        rounds[-1]["forecasts"] = 1
        self.assertEqual(used_rows(data, rounds), 18)
        rounds[-1]["forecasts"] = 0
        self.assertEqual(used_rows(data, rounds), 7)
        self.assertEqual(used_rows([], rounds), 0)
        with self.assertRaises(ValueError):
            used_rows(data[:2], rounds)

    def test_use_only_root_for_retrieval(self):
        keys = mx.arange(11, dtype=mx.float32)[:, None] * mx.ones((1, 128))
        query = mx.ones((1, 6, 128))
        for children in (query, -100 * query, mx.zeros((19, 6, 128))):
            mixed = mx.concatenate([query, children])
            self.assertEqual(salient(keys, mixed, 4).tolist(), [3, 7, 10])
        self.assertEqual(salient(keys, -query, 4).tolist(), [0, 4, 8])
        with self.assertRaises(ValueError):
            salient(keys, query[:0], 4)

    def test_overlap_has_unit_mass(self):
        pos = np.array([0, 3, 8, 11])
        weights = np.log(np.array([1, 4, 3, 1], dtype=np.float32))
        live = np.array([0, 3, 5, 12])
        bias, new = combine_bias(pos, weights, live)
        self.assertEqual(new, 2)
        np.testing.assert_allclose(np.exp(bias), [0, 0, 3, 1, 1, 1, 1, 1])
        np.testing.assert_allclose(np.exp(weights), [1, 4, 3, 1])
        with self.assertRaises(ValueError):
            combine_bias(pos, weights, live[::-1])

    def test_refresh_replaces_and_restores(self):
        tracker = LiveRows(16, band=4)
        pos = mx.array([0, 4, 8, 12])
        for h in range(2):
            tracker.remember(1, h, pos, mx.zeros((4,)))
        keys = mx.arange(16, dtype=mx.float32)[:, None] * mx.ones((1, 128))
        values = keys + 123
        origin = tuple(mx.stack([a[::4]] * 2)[None] for a in (keys, values))
        bank = [None, (*origin, mx.zeros((1, 2, 4)))]
        for i, sign in enumerate((1, -1, 1)):
            tracker.begin()
            for h in range(2):
                for start in (0, 8):
                    chunk = slice(start, start + 8)
                    query = mx.ones((2, 6, 128)) * sign
                    tracker.collect(1, h, start, keys[chunk], values[chunk], query)
            tracker.apply(1, bank)
            tracker.finish()
            k, v, bias = bank[1]
            self.assertEqual(k.shape, (1, 2, 8, 128))
            self.assertTrue(mx.all(v == k + 123).item())
            self.assertTrue(mx.all(k[:, :, :4] == origin[0]).item())
            self.assertEqual(mx.sum(mx.isinf(bias)).item(), 8 if i == 1 else 0)
        self.assertEqual([r["outside_base"] for r in tracker.history], [8, 0, 8])
        a, b, c = (r["positions_sha256"] for r in tracker.history)
        self.assertNotEqual(a, b)
        self.assertEqual(a, c)

    def test_reject_incomplete_updates(self):
        tracker = LiveRows(8, 4)
        with self.assertRaises(ValueError):
            tracker.remember(1, 0, mx.array([0, 0]), mx.zeros((2,)))
        tracker.remember(1, 0, mx.array([0, 1]), mx.zeros((2,)))
        tracker.begin()
        with self.assertRaises(RuntimeError):
            tracker.begin()
        with self.assertRaises(RuntimeError):
            tracker.finish()

    def test_wider_paths_keep_parents_private(self):
        nodes = [(-1, [5])] + [((i - 1) // 2, [i]) for i in range(1, 32)]
        with self.assertRaises(ValueError):
            paths(nodes)
        idx, lens = paths(nodes, limit=32)
        self.assertEqual(idx[31, : lens[31]].tolist(), [0, 1, 3, 7, 15, 31])
        with self.assertRaises(ValueError):
            paths(nodes + [(31, [5])], limit=32)


class WideArithmetic(unittest.TestCase):
    def test_processor_tiles_keep_fp32_carries(self):
        try:
            check_backend()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        rng = np.random.default_rng(894)

        def arr(*shape):
            return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(
                mx.bfloat16
            )

        q = arr(12, 6, 128)
        k, v = arr(131104, 128), arr(131104, 128)
        tk, tv = arr(12, 48, 128), arr(12, 48, 128)
        lengths = mx.array([1 + 3 * i for i in range(12)], mx.int32)

        def calculate(size):
            part = feed_tiles(
                q,
                k[:-32],
                v[:-32],
                tk,
                tv,
                lengths,
                None,
                False,
                single_exp=True,
                tile_rows=size,
            )
            out = feed_tiles(
                q,
                k[-32:],
                v[-32:],
                tk,
                tv,
                lengths,
                part,
                True,
                single_exp=True,
                tile_rows=size,
            )
            mx.eval(part, out)
            return [np.asarray(y.view(mx.uint32)) for y in part], raw(out)

        expected, y = calculate(16384)
        for size in (65536, 131072):
            states, z = calculate(size)
            for a, b in zip(states, expected, strict=True):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(y, z)
        with self.assertRaises(ValueError):
            calculate(63)

    def test_single_exponential_preserves_each_candidate(self):
        try:
            check_backend()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        rng = np.random.default_rng(54221)

        def array(*shape):
            return mx.array(rng.normal(size=shape).astype("float32")).astype(
                mx.bfloat16
            )

        n = 16413
        k, v = array(n, 128), array(n, 128)
        q = array(32, 6, 128)
        tk, tv = array(32, 79, 128), array(32, 79, 128)
        lengths = [1 + (i * 17) % 79 for i in range(32)]
        for scale in (0.0, 1.3, 21.0):
            query = q * scale
            truth = []
            for i, end in enumerate(lengths):
                full = [
                    mx.concatenate([x, y[i, :end]], axis=0)[None, None]
                    for x, y in ((k, tk), (v, tv))
                ]
                ref = mx.fast.scaled_dot_product_attention(
                    query[i][None, :, None], *full, scale=128**-0.5
                )
                truth.append(ref[0, :, 0])
            expected = raw(mx.stack(truth))
            for w in (1, 17, 20, 32):
                lens = mx.array(lengths[:w], mx.int32)
                prefix = feed_tiles(
                    query[:w],
                    k[:8192],
                    v[:8192],
                    tk[:w],
                    tv[:w],
                    lens,
                    None,
                    False,
                    single_exp=True,
                )
                out = feed_tiles(
                    query[:w],
                    k[8192:],
                    v[8192:],
                    tk[:w],
                    tv[:w],
                    lens,
                    prefix,
                    True,
                    single_exp=True,
                )
                np.testing.assert_array_equal(raw(out), expected[:w])
