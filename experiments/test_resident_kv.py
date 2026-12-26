"""Bit-level tests of Metal unpacking and stock-versus-resident trials."""

import os
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import numpy as np

from resident_kv import build, expand, pack, validate


class PackedWords(unittest.TestCase):
    def test_all_patterns_and_padding(self):
        # Include zeros, denormals, infinities and NaN payloads. No FP operations.
        x = np.arange(65536, dtype=np.uint16).reshape(1, 2, 256, 128)
        data = pack(x)
        validate(data, 256, sha256(x).hexdigest())
        for width in [1, 256, 257]:
            t = np.arange(256 * width, dtype=np.uint16).reshape(1, 2, width, 128)
            y = expand(data, mx.array(t).view(mx.bfloat16))
            np.testing.assert_array_equal(
                np.asarray(y.view(mx.uint16)), np.concatenate([x, t], axis=2)
            )
        with self.assertRaises(ValueError):
            validate(data, 256, "0" * 64)
        with self.assertRaises(ValueError):
            validate(data, 255, sha256(x).hexdigest())

    def test_exception_table(self):
        for n in [1, 5, 511, 513]:
            x = np.full(n * 256, 0xBF80, dtype=np.uint16)
            validate(pack(x), n, sha256(x).hexdigest())
            x[::1024] = 0
            x[-1] = 0xFFFF
            validate(pack(x), n, sha256(x).hexdigest())
        with self.assertRaises(ValueError):
            pack(x[:-1])

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires Qwen")
    def test_private_prefix(self):
        from experiment import encode
        from kv_rebuild import Session

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "session"
            s = Session(mode="stock")
            s.ingest_ids(encode(s.tok, "A private record. " * 200)[:515])
            s.save_session(root)
            query = encode(s.tok, "The city is")
            expected = s.generate(query, 6, False)[0]
            del s
            build(root)
            with self.assertRaises(FileExistsError):
                build(root)
            s = Session(mode="resident").open(root)
            for _ in range(2):
                out, _, read = s.generate(query, 6, False)
                self.assertEqual(out, expected)
                self.assertEqual(read, 0)


class ParityReports(unittest.TestCase):
    def test_saved_trials(self):
        import json

        from resident_trial import compare

        root = Path(__file__).resolve().parents[1] / "runs/reader"
        for n in (65536, 130560):

            def read(mode, n=n):
                return json.loads((root / f"{mode}-{n}.json").read_bytes())

            stock = read("parity-stock")
            actual = read("parity-resident")
            baseline = read("stock")
            checks = compare(stock, actual)
            self.assertTrue(checks["parity"])
            self.assertTrue(checks["reads"])
            self.assertEqual(actual["tokens"], n)
            self.assertEqual(actual["manifest_sha256"], baseline["manifest_sha256"])
            self.assertEqual(actual["ids"], baseline["stream"])
            self.assertEqual(
                [r["logits"] for r in actual["answers"]],
                [r["logits"] for r in baseline["answers"]],
            )
            self.assertLess(actual["packed_bytes"], actual["kv_bytes"])
            self.assertEqual(
                actual["setup_kv_reads"], n * 28672 + actual["packed_bytes"]
            )
            for report in (stock, actual):
                self.assertEqual(len(report["ids"]), 256)
                self.assertAlmostEqual(
                    report["decode_tps"], 255 / (report["seconds"] - report["first_s"])
                )
                self.assertGreaterEqual(report["peak_bytes"], report["peak_decode"])
                self.assertTrue(all(len(h) == 64 for h in report["logits"]))
            if n == 65536:
                self.assertTrue(all(checks.values()))
            for key in ("logits", "ids", "answers"):
                corrupted = [*actual[key]]
                corrupted[-1] = None
                with self.assertRaisesRegex(ValueError, key):
                    compare(stock, {**actual, key: corrupted})
