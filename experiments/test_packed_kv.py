"""Bit preservation, framing, validation and partial reads across segments."""

import fcntl
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from packed_archive import (
    FORMAT,
    HEAD_ROW,
    LAYERS,
    MappedArchive,
    PackedArchive,
    ParallelArchive,
    UncachedArchive,
    segment_path,
    write_segment,
)
from packed_kv import (
    PAGE,
    decode_page,
    encode_page,
    map_head,
    read_head,
    read_range,
    write_head,
)


class PackedKVTests(unittest.TestCase):
    def test_mapped_malformed_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame.kvp"
            for content in (
                b"x",
                bytes(4),
                b"\x04\x00\x00\x00abc",
                b"\x04\x00\x00\x00\xf4xxx",
            ):
                path.write_bytes(content)
                with self.assertRaises(ValueError):
                    map_head(path, 4, bytearray(4))
            path.unlink()
            raw = np.arange(65536, dtype="<u2").tobytes()
            write_segment(path, raw)
            dst = bytearray(len(raw))
            self.assertEqual(map_head(path, len(raw), dst), path.stat().st_size)
            self.assertEqual(dst, raw)
            path.write_bytes(path.read_bytes() + b"bad")
            with self.assertRaisesRegex(ValueError, "Trailing"):
                map_head(path, len(raw), dst)

    def test_sparse_pages(self):
        raw = bytes(PAGE) + b"\x01\x02\x40\x80" * (PAGE // 4) + b"abcd" * 75
        stream = io.BytesIO()
        total = write_head(stream, raw)
        for pos, size in [
            (0, 4),
            (PAGE - 4, 8),
            (PAGE, 16),
            (2 * PAGE - 4, 304),
            (2 * PAGE, 300),
        ]:
            stream.seek(0)
            buf = bytearray(size)
            used = read_range(stream, len(raw), pos, buf)
            self.assertEqual(buf, raw[pos : pos + size])
            self.assertLess(used, total)
        for pos in (-4, 1, len(raw) - 2, len(raw)):
            with self.assertRaises(ValueError):
                read_range(stream, len(raw), pos, bytearray(4))
        with self.assertRaises(ValueError):
            read_range(
                io.BytesIO(stream.getvalue()[:-1]), len(raw), 2 * PAGE, bytearray(4)
            )

    def roundtrip(self, values):
        data = bytes(encode_page(values))
        decoded = bytearray(values.nbytes)
        decode_page(data, decoded)
        self.assertEqual(decoded, values.tobytes())
        return data

    def test_all_bf16_payloads_and_fallback(self):
        self.assertEqual(self.roundtrip(np.arange(65536, dtype="<u2"))[0], 255)
        # Force patches in compressed, rather than raw, pages. Include both
        # zeros, infinities, subnormal values and every NaN payload.
        values = np.full(1 << 20, 0x3F80, dtype="<u2")
        values[::16] = np.arange(65536, dtype="<u2")
        values = values[::-1].copy()
        self.assertNotEqual(self.roundtrip(values)[0], 255)

    def test_every_window_and_half(self):
        rng = np.random.default_rng(71)
        for base in range(241):
            vals = (rng.integers(0, 16, 2048, dtype="<u2") + base) << 7
            vals |= rng.integers(0, 65536, len(vals), dtype="<u2") & 0x807F
            self.assertEqual(self.roundtrip(vals)[0], base)

    def test_partial_reads(self):
        values = np.arange((PAGE + HEAD_ROW) // 2, dtype="<u2")
        stream = io.BytesIO()
        self.assertEqual(write_head(stream, values), len(stream.getvalue()))
        for length in (HEAD_ROW, PAGE - HEAD_ROW, PAGE, PAGE + HEAD_ROW):
            stream.seek(0)
            dest = bytearray(length)
            read = read_head(stream, values.nbytes, dest)
            self.assertEqual(dest, values[: length // 2].tobytes())
            self.assertEqual(stream.tell(), read)

    def test_invalid_pages(self):
        for data in (
            b"",
            bytes([251]) + bytes(48),
            bytes(49) + b"\xff" * 4,
            bytes(8),
            bytes(100),
        ):
            with self.assertRaises(ValueError):
                decode_page(data, bytearray(64))
        for broken in (b"", b"\x01", b"\xff" * 4, b"\x60\0\0\0x"):
            with self.assertRaises(ValueError):
                read_head(io.BytesIO(broken), 128, bytearray(128))
        with self.assertRaises(ValueError):
            decode_page(bytes(49), memoryview(bytearray(65))[1:])

    def test_segments_follow_positions(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            identity = {"tokens": 5}
            parts = []
            for start, rows in ((0, 2), (2, 3)):
                layers = []
                for layer in range(LAYERS):
                    entries = {}
                    for head in (0, 1):
                        for key in ("k", "v"):
                            path = segment_path(root, start, layer, head, key)
                            data = np.full(
                                rows * 128,
                                100 * start + 4 * layer + 2 * head + (key == "v"),
                                dtype="<u2",
                            )
                            entries[f"{head}{key}"] = write_segment(path, data)
                    layers.append(entries)
                parts.append({"start": start, "rows": rows, "layers": layers})
            (root / "packed.json").write_text(
                json.dumps({"format": FORMAT, "identity": identity, "segments": parts})
            )
            store = PackedArchive(root, identity)
            for count in range(1, 6):
                out = np.empty((count, 128), dtype="<u2")
                store.read_head_into(17, 1, "v", out)
                self.assertTrue(np.all(out[:2] == 71))
                self.assertTrue(np.all(out[2:] == 271))
            self.assertEqual(store.bytes_read, 15 * HEAD_ROW)
            with ThreadPoolExecutor(1) as pool:
                parallel = ParallelArchive(root, identity, pool)
                k = np.empty((4, 128), dtype="<u2")
                v = np.empty_like(k)
                parallel.read_pair(17, 1, k, v)
                self.assertTrue(np.all(k[:2] == 70))
                self.assertTrue(np.all(k[2:] == 270))
                self.assertTrue(np.all(v == k + 1))
                self.assertEqual(parallel.bytes_read, 8 * HEAD_ROW)
                self.assertGreater(parallel.packed_read, 0)
            with ThreadPoolExecutor(4) as pool:
                mapped = MappedArchive(root, identity, pool)
                mk, mv = np.empty_like(k), np.empty_like(v)
                mapped.read_pair(17, 1, mk, mv)
                np.testing.assert_array_equal(mk, k)
                np.testing.assert_array_equal(mv, v)
                self.assertEqual(mapped.packed_read, parallel.packed_read)
                self.assertEqual(mapped.bytes_read, parallel.bytes_read)
                mk.fill(0)
                mv.fill(0)
                mapped.read_head_into(17, 1, "k", mk)
                mapped.read_head_into(17, 1, "v", mv)
                np.testing.assert_array_equal(mk, k)
                np.testing.assert_array_equal(mv, v)
                self.assertEqual(mapped.packed_read, 2 * parallel.packed_read)
                self.assertEqual(mapped.bytes_read, 2 * parallel.bytes_read)
                with self.assertRaises(ValueError):
                    mapped.read_head_into(17, 1, "bad", mv)
                if hasattr(fcntl, "F_NOCACHE"):
                    direct = UncachedArchive(root, identity, pool)
                    mk.fill(0)
                    mv.fill(0)
                    direct.read_pair(17, 1, mk, mv)
                    np.testing.assert_array_equal(mk, k)
                    np.testing.assert_array_equal(mv, v)
                    self.assertEqual(direct.packed_read, parallel.packed_read)
                    self.assertEqual(direct.bytes_read, parallel.bytes_read)
                with self.assertRaises(ValueError):
                    mapped.read_pair(17, 1, mk, mv[:1])
            with self.assertRaises(ValueError):
                PackedArchive(root, {"tokens": 4})
            with self.assertRaises(ValueError):
                PackedArchive(root, identity, parts[::-1])
            path = segment_path(root, 2, 0, 0, "v")
            path.write_bytes(bytes(path.stat().st_size))
            with self.assertRaises(ValueError):
                PackedArchive(root, identity)


if __name__ == "__main__":
    unittest.main()
