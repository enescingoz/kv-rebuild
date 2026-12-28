"""Integrity and bit-level edge cases for optional Qwen4 correction data."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .rewind_report import REFERENCES, ROOT, audit_index

try:
    import mlx.core as mx

    from .rewind_index import GDN, CorrectionIndex, _correct, _pack
except ImportError:
    mx = None


class CorrectionEvidenceTest(unittest.TestCase):
    def test_same_trajectories(self):
        location = ROOT.parents[1] / "research" / "rewind"
        for case in REFERENCES:
            with self.subTest(case=case):
                old, new = (
                    json.loads((location / f"{case}-{name}.json").read_bytes())
                    for name in ("report", "indexed")
                )
                result = audit_index(old, new)
                self.assertEqual(result["uncorrected_changed"], 60)
                self.assertLess(result["corrected_bytes_per_step"], 200000)
                for key in (
                    "codes_bytes",
                    "uncorrected_changed_tensors",
                    "in_memory_offsets_bytes",
                ):
                    bad = copy.deepcopy(new)
                    bad["correction_index"][key] = 0
                    with self.assertRaises(ValueError):
                        audit_index(old, bad)
                for key in ("index_bytes", "tape_sha256", "steps", "weight_bytes"):
                    bad = copy.deepcopy(new)
                    bad["correction_index"]["build"][key] = 0
                    with self.assertRaises(ValueError):
                        audit_index(old, bad)
                bad = copy.deepcopy(new)
                bad["correction_index"]["paired_seconds"]["inputs"].pop()
                with self.assertRaises(ValueError):
                    audit_index(old, bad)
                with self.assertRaises(ValueError):
                    audit_index(old, {**new, "state_hashes_sha256": "f" * 64})


@unittest.skipIf(mx is None, "Requires pinned MLX runtime")
class CorrectionKernelTest(unittest.TestCase):
    def test_bit_patterns_and_word_boundaries(self):
        # All 65,536 bit patterns, including the sign bit, NaNs and infinities,
        # without performing a single arithmetic operation in BF16.
        target = mx.arange(65536).astype(mx.uint16)
        a = mx.arange(65536)
        for guess in (
            target,
            (a + 1).astype(mx.uint16),
            (a - 1).astype(mx.uint16),
            (a ^ 0xFFFF).astype(mx.uint16),
            (a + mx.where(a % 17 == 0, 511, (a % 3) - 1)).astype(mx.uint16),
        ):
            row = _pack(target, guess)
            for n in (1, 15, 16, 17, 31, 32, 33, 1023, 2048, 65536):
                self.assertTrue(
                    mx.array_equal(_correct(guess[:n], row), target[:n]).item()
                )
        with self.assertRaises(ValueError):
            _pack(target[:17], target[:17])
        with self.assertRaises(ValueError):
            _correct(target, _pack(target[:32], target[:32]))

    def test_bound_to_recording_and_layout(self):
        target = mx.arange(8192).astype(mx.uint16)
        row = _pack(target, target)
        tape = SimpleNamespace(checksum="a" * 64, length=1)
        index = CorrectionIndex(tape, {i: row for i in GDN})
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "a.safetensors"
            signature = index.save(dest)
            self.assertEqual(dest.stat().st_mode & 0o777, 0o600)
            saved = CorrectionIndex.load(tape, dest, signature)
            self.assertTrue(
                mx.array_equal(_correct(target, saved.rows[0]), target).item()
            )
            with self.assertRaises(FileExistsError):
                index.save(dest)
            with self.assertRaisesRegex(ValueError, "checksum"):
                CorrectionIndex.load(tape, dest, "f" * 64)
            other = SimpleNamespace(checksum="b" * 64, length=1)
            with self.assertRaisesRegex(ValueError, "different tape"):
                CorrectionIndex.load(other, dest, signature)
            with self.assertRaisesRegex(ValueError, "Wrong rewind tape"):
                saved.projector(other, 0, None)
            saved.rows[0] = row[0], row[1], mx.zeros((2,), mx.uint16)
            path = Path(tmp) / "b.safetensors"
            bad = saved.save(path)
            with self.assertRaisesRegex(ValueError, "literal"):
                CorrectionIndex.load(tape, path, bad)

    def test_cli(self):
        from .rewind_chat import parse

        base = ["--model", "M", "--from", "a"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = str(Path(tmp) / "new")
            self.assertEqual(
                parse([*base, "--make-index", folder]).make_index, Path(folder)
            )
            self.assertEqual(
                parse([*base, "--index", folder, "--after", "1"]).index, Path(folder)
            )
            for args in (
                [*base, "--make-index", tmp],
                [*base, "--after", "2", "--make-index", folder],
                [
                    "--model",
                    "M",
                    "--index",
                    "file",
                    "--prompt",
                    "hello",
                    "--output",
                    folder,
                ],
            ):
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    parse(args)
