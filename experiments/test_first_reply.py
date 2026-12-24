"""Negative controls for the joined reader."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx

from first_reply import CheckedArchive, ReplayCheck
from packed_archive import FORMAT, HEAD_ROW, segment_path, write_segment


class FirstReplyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        files = {}
        for h in (0, 1):
            for key in ("k", "v"):
                files[f"{h}{key}"] = write_segment(
                    segment_path(root, 0, 0, h, key), bytes(2 * HEAD_ROW)
                )
        manifest = {
            "format": FORMAT,
            "identity": {"tokens": 2},
            "segments": [{"start": 0, "rows": 2, "layers": [files]}],
        }
        data = json.dumps(manifest).encode()
        (root / "packed.json").write_bytes(data)
        self.report = {
            "identity": manifest["identity"],
            "manifest_sha256": sha256(data).hexdigest(),
            "segments": [{"end": 2}],
            "packed_bytes": sum(f["bytes"] for f in files.values()),
        }
        self.pool = ThreadPoolExecutor(2)
        self.addCleanup(self.pool.shutdown)

    def open(self, joined=True):
        with patch("packed_archive.LAYERS", 1):
            return CheckedArchive(self.root, self.report, self.pool, joined)

    def test_corrupt_file_after_open(self):
        reader = self.open()
        path = segment_path(self.root, 0, 0, 0, "v")
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "checksum"):
            reader.read_pair(0, 0, bytearray(HEAD_ROW * 2), bytearray(HEAD_ROW * 2))
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.open(False)

    def test_manifest_and_boundary_must_match(self):
        self.report["segments"][0]["end"] = 1
        with self.assertRaisesRegex(ValueError, "boundaries"):
            self.open()
        (self.root / "packed.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "Manifest"):
            self.open()

    def test_one_complete_scan(self):
        for joined in (True, False):
            reader = self.open(joined)
            for h in (0, 1):
                reader.read_pair(0, h, bytearray(HEAD_ROW * 2), bytearray(HEAD_ROW * 2))
            self.assertEqual(
                reader.packed_read, (1 if joined else 2) * reader.packed_bytes
            )

    def test_detect_change_before_overwrite(self):
        with ReplayCheck(513, layers=1) as scratch:
            scratch.live.available = 513
            scratch.live.head = 1
            scratch.live.buffers[1][-1] = 1
            x = mx.zeros((1, 2, 512, 128), dtype=mx.bfloat16)
            with self.assertRaisesRegex(ValueError, "Replayed KV"):
                scratch.attend(None, None, 1, (x, x))
