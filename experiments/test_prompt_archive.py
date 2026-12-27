"""Guard the first-token release while validating the original packed frames."""

import fcntl
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch

from packed_kv import PAGE, write_head
from prompt_archive import PromptArchive, PromptChecks
from segment_verify import SegmentReader


@unittest.skipUnless(hasattr(fcntl, "F_NOCACHE"), "Needs macOS file cache hints")
class FirstPass(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.checks = PromptChecks()

    def store(self, name, original, *, trailing=b"", incorrect=False):
        path = self.root / name
        with path.open("xb") as stream:
            write_head(stream, original)
            stream.write(trailing)
        packed = path.read_bytes()
        digest = sha256(packed + (b"x" if incorrect else b"")).hexdigest()
        meta = {"bytes": len(packed), "sha256": digest}
        self.checks.register(path, meta)
        return path, meta

    def test_complete_and_reuse(self):
        original = bytes(PAGE) + bytes(range(256))
        rows = [self.store(str(i), original) for i in range(4)]
        with self.assertRaises(ValueError):
            self.checks.register(*rows[0])
        with self.assertRaises(ValueError):
            self.checks.seal(4)

        def read(item):
            path, meta = item
            buf = bytearray(len(original))
            n = self.checks.read(path, len(original), buf)
            self.assertEqual(buf, original)
            self.assertEqual(n, meta["bytes"])

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(read, rows))
            with self.assertRaises(ValueError):
                read(rows[0])
            with self.assertRaises(ValueError):
                self.checks.seal(3)
            self.checks.seal(4)
            self.assertTrue(self.checks.sealed)
            list(pool.map(read, rows))
        # Replace an already checked file with an equal-length copy.
        path, _ = rows[0]
        duplicate = self.root / "other"
        duplicate.write_bytes(path.read_bytes())
        duplicate.replace(path)
        with self.assertRaises(ValueError):
            read(rows[0])

    def test_reject_partial_extra_or_corrupt_files(self):
        data = bytes(range(256))
        wrong, _ = self.store("wrong", data, incorrect=True)
        extra, _ = self.store("long", data, trailing=b"x")
        ok, _ = self.store("ok", data)
        for path in (wrong, extra):
            with self.assertRaises(ValueError):
                self.checks.read(path, 256, bytearray(256))
        with self.assertRaises(ValueError):
            self.checks.read(ok, 256, bytearray(128))
        self.assertFalse(self.checks.checked)
        self.checks.read(ok, 256, bytearray(256))
        with self.assertRaises(ValueError):
            self.checks.seal(3)
        self.assertFalse(self.checks.sealed)

    def test_change_before_first_prediction(self):
        path, _ = self.store("k", bytes(256))
        self.checks.read(path, 256, bytearray(256))
        path.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.checks.seal(1)

    def test_archive_counts_before_sealing(self):
        archive = object.__new__(PromptArchive)
        archive.checks = self.checks
        archive.packed_read = 12
        archive.packed_bytes = 13
        archive.segments = [{}]
        with self.assertRaises(ValueError):
            archive.finish_prompt()
        archive.packed_read = 13
        with self.assertRaises(ValueError):
            archive.finish_prompt()


class BeforeRelease(unittest.TestCase):
    def test_failed_prompt_check_never_emits(self):
        reader = object.__new__(SegmentReader)
        reader.archive = Mock(size=65536, bytes_read=0, packed_read=0)
        reader.archive.finish_prompt.side_effect = ValueError(
            "Incomplete prompt checks"
        )
        reader.pipeline = True
        reader.band = 0
        reader.large = False
        reader.table = Mock()
        emitted = []
        with (
            patch("priority_verify.check_backend"),
            patch("segment_verify.head"),
            patch("segment_verify.PrefetchHead") as work,
            patch(
                "segment_verify.prepare", return_value=({"token": 42}, None, None, None)
            ),
            self.assertRaisesRegex(ValueError, "Incomplete prompt checks"),
        ):
            reader.generate([1], 1, on_tokens=emitted.extend)
        work.return_value.__exit__.assert_called_once()
        self.assertFalse(emitted)
