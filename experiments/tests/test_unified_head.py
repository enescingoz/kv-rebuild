"""Check causal prefill and branch isolation, independent of weights and data."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from dense_archive import cache_file
from dense_reference import raw
from unified_head import UnifiedHead


def attend(q, k, v):
    return mx.fast.scaled_dot_product_attention(
        q, k, v, scale=128**-0.5, mask="causal" if q.shape[2] > 1 else None
    )


def sample(n):
    return tuple(
        mx.random.normal((1, n, count, 128)).transpose(0, 2, 1, 3).astype(mx.bfloat16)
        for count in (6, 2, 2)
    )


class UnifiedTests(unittest.TestCase):
    def test_append_then_reuse(self):
        mx.random.seed(1092)
        scratch = UnifiedHead(96)
        for head in range(2):
            scratch.start(head)
            keys, values = [], []
            for n in (32, 32, 13):
                q, k, v = sample(n)
                keys.append(k[:, head : head + 1])
                values.append(v[:, head : head + 1])
                target = attend(
                    q, mx.concatenate(keys, axis=2), mx.concatenate(values, axis=2)
                )
                result = scratch.append(q, 128**-0.5, (k, v))
                np.testing.assert_array_equal(raw(result), raw(target))
            self.assertEqual(scratch.available, 77)
            for prefix, n in ((77, 1), (77, 3), (26, 2)):
                q, k, v = sample(n)
                kw = mx.concatenate(
                    [
                        mx.concatenate(keys, axis=2)[:, :, :prefix],
                        k[:, head : head + 1],
                    ],
                    axis=2,
                )
                vw = mx.concatenate(
                    [
                        mx.concatenate(values, axis=2)[:, :, :prefix],
                        v[:, head : head + 1],
                    ],
                    axis=2,
                )
                expected = raw(attend(q, kw, vw)).copy()
                result = scratch.attend(q, 128**-0.5, prefix, (k, v))
                np.testing.assert_array_equal(raw(result), expected)
            with self.assertRaises(ValueError):
                scratch.attend(q, 128**-0.5, 77, (k, v))

    def test_repeated_reads_leave_file_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = SimpleNamespace(root=root, size=32, bytes_read=0)
            _, keys, values = sample(32)
            for key, data in zip(("k", "v"), (keys, values), strict=True):
                cache_file(root, 0, key).write_bytes(raw(data).tobytes())
            s = UnifiedHead(32)
            for h in (0, 1, 0):
                s.load(source, 0, h, 22)
                q, k, v = sample(6)
                y = s.attend(q, 128**-0.5, 22, (k, v))
                expected = attend(
                    q,
                    *[
                        mx.concatenate([x[:, h : h + 1, :22], t[:, h : h + 1]], axis=2)
                        for x, t in ((keys, k), (values, v))
                    ],
                )
                np.testing.assert_array_equal(raw(y), raw(expected))
            self.assertEqual(source.bytes_read, 22 * 3 * 2 * 128 * 2)
            for key, data in zip(("k", "v"), (keys, values), strict=True):
                self.assertEqual(
                    cache_file(root, 0, key).read_bytes(), raw(data).tobytes()
                )
            cache_file(root, 0, "v").write_bytes(b"")
            with self.assertRaises(ValueError):
                s.load(source, 0, 1, 22)
            self.assertEqual(s.available, 0)

    def test_bounds(self):
        s = UnifiedHead(12)
        s.start(1)
        q, k, v = sample(16)
        with self.assertRaises(ValueError):
            s.append(q, 128**-0.5, (k, v))
        with self.assertRaises(ValueError):
            s.append(q[:, :, :3], 128**-0.5, (k, v))
        with self.assertRaises(ValueError):
            s.start(2)


if __name__ == "__main__":
    unittest.main()
