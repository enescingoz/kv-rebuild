"""Small tests for the allocation-bounded full-width verifier."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx

from dense_reference import BLOCK, fingerprint, raw
from full_reference import init_cache, tensor_signature
from reference_checkpoint import Journal
from staged_dense import HIDDEN
from streamed_reference import FullWidthBuffer, forward, read_rows


def pair(n):
    shape = (1, 2, n, 128)
    return tuple(mx.random.normal(shape).astype(mx.bfloat16) for _ in range(2))


class DirectTests(unittest.TestCase):
    def test_trim_and_overwrite_both_heads(self):
        cache = FullWidthBuffer(init_cache(0, BLOCK, 0, None, None))
        self.assertFalse(hasattr(cache, "bits"))
        prefix = pair(BLOCK)
        cache.update_and_fetch(*prefix)
        cache.update_and_fetch(*pair(11))
        self.assertEqual(cache.trim(11), 11)
        replacement = pair(6)
        observed = cache.update_and_fetch(*replacement)
        for p, r, t in zip(prefix, replacement, observed, strict=True):
            self.assertEqual(
                fingerprint(mx.concatenate([p, r], axis=2)), fingerprint(t)
            )
        self.assertEqual(cache.offset, BLOCK + 6)
        with self.assertRaisesRegex(ValueError, "append"):
            cache.update_and_fetch(*pair(BLOCK))
        self.assertEqual(cache.offset, BLOCK + 6)
        self.assertEqual(
            [tensor_signature(x, BLOCK) for x in (cache.keys, cache.values)],
            [fingerprint(x) for x in prefix],
        )

    def test_unpublished_layer_does_not_replace_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            first = Journal(path, {"input": 1})
            row = mx.zeros((1, 2, HIDDEN), dtype=mx.bfloat16)
            first.commit([row], [], [["a", "b"]], [1.1])
            with (
                self.assertRaises(InterruptedError),
                first.writing([["a", "b"], ["c", "d"]], [1.1, 2]) as append,
            ):
                append(row)
                raise InterruptedError
            restarted = Journal(path, {"input": 1})
            source, hashes, _ = restarted.validated([["a", "b"], ["c", "d"]])
            self.assertEqual(hashes, [["a", "b"]])
            with source.open("rb") as stream:
                self.assertEqual(fingerprint(read_rows(stream, 2)), fingerprint(row))
                with self.assertRaisesRegex(ValueError, "Truncated"):
                    read_rows(stream, 1)

    def test_incomplete_and_contaminated_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "in"
            f.write_bytes(
                raw(mx.zeros((1, BLOCK + 4, HIDDEN), dtype=mx.bfloat16)).tobytes()
            )
            kv = pair(BLOCK)
            expected = [fingerprint(x) for x in kv]
            starts = []

            def step(layer, cache, rows):
                starts.append(cache.offset)
                w = rows[0].shape[1]
                cache.update_and_fetch(*(kv if w == BLOCK else pair(w)))

            def check(widths, target):
                starts.clear()
                cache = FullWidthBuffer(init_cache(0, BLOCK, 0, None, None))
                with patch("streamed_reference.pass_rows", step):
                    return forward(
                        None, cache, f, lambda x: None, widths, BLOCK, target
                    )

            widths = [[BLOCK], [1, 1], [2]]
            self.assertEqual(check(widths, expected), expected)
            self.assertEqual(starts, [0, BLOCK, BLOCK + 1, BLOCK])
            with self.assertRaisesRegex(ValueError, "Different full-width"):
                check(widths, ["bad", "value"])
            self.assertEqual(starts, [0])
            with self.assertRaisesRegex(ValueError, "Unexpected reference"):
                check([[BLOCK], [3]], expected)
            with self.assertRaisesRegex(ValueError, "Truncated"):
                check([[BLOCK], [5]], expected)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                check([[BLOCK - 1], [5]], expected)
