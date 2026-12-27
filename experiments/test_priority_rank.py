"""The fused ranker approximates weights for drafts only."""

import unittest

import mlx.core as mx
import numpy as np

from grouped_metal import check_backend
from priority_cache import projected_mass, retained_pair
from priority_rank import fused_mass


class FusedRank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            check_backend()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    @staticmethod
    def rope(q, offset):
        return mx.fast.rope(
            q, 128, traditional=False, base=1e6, scale=1.0, offset=offset
        )

    def test_compare_across_tiles_and_batches(self):
        rng = np.random.default_rng(5820)
        for n, p, scale in (
            (4, 1, 0),
            (1024, 1, 0.15),
            (1028, 3, 1.0),
            (12924, 7, 8.0),
            (8832, 21, 2.0),
        ):
            with self.subTest(rows=n, prompt=p):
                k = mx.array(rng.standard_normal((n, 128), dtype="f")).astype(
                    mx.bfloat16
                )
                q = mx.array(
                    rng.standard_normal((1, 6, p, 128), dtype="f") * scale
                ).astype(mx.bfloat16)
                out = fused_mass(k, q, self.rope)
                ref = projected_mass(k, q, self.rope)
                self.assertEqual((out.shape, out.dtype), ((n,), mx.float32))
                self.assertAlmostEqual(mx.sum(out).item(), 1.0, places=5)
                np.testing.assert_allclose(
                    np.asarray(out), np.asarray(ref), atol=5e-6, rtol=3e-4
                )

    def test_full_pilot_matches_reference_with_multiple_batches(self):
        rng = np.random.default_rng(184)
        q = mx.array(rng.standard_normal((1, 6, 24, 128), dtype="f")).astype(
            mx.bfloat16
        )
        k = mx.array(rng.standard_normal((8192, 128), dtype="f")).astype(mx.bfloat16)
        z = fused_mass(k, q, self.rope, window=24)
        ref = projected_mass(k, q, self.rope, window=24)
        np.testing.assert_allclose(np.asarray(z), np.asarray(ref), atol=5e-6, rtol=3e-4)
        self.assertGreater(
            mx.sum(mx.abs(z - fused_mass(k, q, self.rope))).item(), 0.0001
        )
        for fn in (fused_mass, projected_mass):
            with self.assertRaises(ValueError):
                fn(k, q, self.rope, window=0)

    def test_reject_incompatible_formats(self):
        k = mx.ones((1024, 128), mx.bfloat16)
        q = mx.ones((1, 6, 8, 128), mx.bfloat16)
        for keys, query in (
            (k[:1023], q),
            (k[:0], q),
            (k.astype(mx.float32), q),
            (k, q.astype(mx.float32)),
            (k, q[:, :, :0]),
            (k, q[:, :3]),
            (k[:, :64], q),
        ):
            with self.assertRaises(ValueError):
                fused_mass(keys, query, self.rope)

    def test_unaligned_reverts_to_baseline(self):
        k = mx.ones((32769, 128), mx.bfloat16)
        q = mx.ones((1, 6, 1, 128), mx.bfloat16)
        args = ((k, -k), q, self.rope, 8, 0)
        (_, _, bias), slots = retained_pair(*args, fused=True)
        (_, _, expected), ref = retained_pair(*args)
        np.testing.assert_array_equal(np.asarray(slots), np.asarray(ref))
        np.testing.assert_array_equal(np.asarray(bias), np.asarray(expected))
