"""The dense experiment can be checked on caller-provided IDs without publishing them."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

import full_reference
import packed_probe
import segmented_dense
from check_seek import save_progress
from cone import VOCAB
from dense_reference import identity, prepare, reference
from native import DEFAULT_MODEL, load_model


class PrivateStreamTests(unittest.TestCase):
    def test_prefix_and_invalid_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokens.u32le"
            values = np.array([4, 9, 0, VOCAB - 1, 37], dtype="<u4")
            values.tofile(path)
            tape, prefix = prepare(None, 4, path)
            np.testing.assert_array_equal(prefix, values[:4])
            np.testing.assert_array_equal(tape.read(0, 4), values[:4])
            with self.assertRaisesRegex(ValueError, "shorter"):
                prepare(None, 6, path)
            path.write_bytes(b"12345")
            with self.assertRaisesRegex(ValueError, "uint32"):
                prepare(None, 1, path)
            np.array([VOCAB], dtype="<u4").tofile(path)
            with self.assertRaises(ValueError):
                prepare(None, 1, path)

    def test_full_length_unspecialized_ids(self):
        n = 4_194_304
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "noise.u32le"
            values = np.random.default_rng(20261223).integers(0, VOCAB, n, dtype="<u4")
            values[:2] = [0, VOCAB - 1]
            values.tofile(path)
            tape, decoded = prepare(None, n, path)
            np.testing.assert_array_equal(decoded, values)
            self.assertLess(len(tape.data), 10_000_000)
            path.write_bytes(path.read_bytes()[:-4])
            with self.assertRaisesRegex(ValueError, "shorter"):
                prepare(None, n, path)

    @unittest.skipUnless(os.environ.get("CHECK_MODEL") == "1", "requires local model")
    def test_after_random_ids_against_stock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "ids.u32le"
            # Unspecialized input. The last 512 IDs are only for the stock control.
            values = np.random.default_rng(1759).integers(0, 150000, 2560, dtype="<u4")
            values.tofile(path)
            model, tok = load_model(DEFAULT_MODEL)
            data = {}
            for n in (1024, 2560):
                tape, ids = prepare(tok, n, path)
                blocks, rows, hashes = reference(model, tok, ids, 4, lambda *a: None)
                data[n] = {
                    "identity": identity(DEFAULT_MODEL, tape, ids),
                    "method": "stock_mlx_lm",
                    "blocks": blocks,
                    "layer_sha256": hashes,
                    "branches": rows,
                }
            del model
            mx.clear_cache()
            args = SimpleNamespace(
                model=DEFAULT_MODEL,
                ids=path,
                native=root / "native.json",
                directory=root / "archive",
                tokens=2048,
                through=2048,
                segment=1024,
                checkpoint_layers=4,
                resume=False,
                reserve_gb=0,
                build=root / "build.json",
                probe=root / "probe.json",
                wide=False,
                mapped=False,
                uncached=False,
                prefetch=False,
                resident=False,
                after=True,
                prompt=None,
                extrapolate=False,
                steps=4,
                reference=None,
                anchor=None,
                checkpoint=None,
            )
            save_progress(args.native, data[1024])
            report = segmented_dense.run(args)
            save_progress(args.build, report)
            result = packed_probe.query(args)
            save_progress(args.probe, result)
            check = full_reference.audit(args)
            self.assertTrue(check["passed"])
            self.assertEqual(report["segments"][-1]["last"], data[2560]["blocks"][3])
            for candidate, stock in zip(
                check["branches"], data[2560]["branches"], strict=True
            ):
                self.assertEqual(candidate["prefix"], 2048)
                self.assertEqual(candidate["scores"], stock["scores"])
            for args.prefetch in ("pair", "keys"):
                both = packed_probe.query(args)
                self.assertTrue(both["prefetch"])
                self.assertEqual(both["prefetch_keys_only"], args.prefetch == "keys")
                for a, b in zip(result["branches"], both["branches"], strict=True):
                    for key in ("scores", "packed_bytes_read", "read_bytes"):
                        self.assertEqual(a[key], b[key])
            values[800] += 1
            values.tofile(path)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                full_reference.audit(args)
