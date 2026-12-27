"""Offline file tests include framing, no truncation and safe checkpoint selection."""

import tempfile
from pathlib import Path
from unittest import TestCase

from .document import completed, decode_document, encode_document
from .history import CHUNK, read_tokens, report_path, save_json, tokens


class Bytes:
    @staticmethod
    def encode_ordinary(text):
        return [198 if n == 10 else n + 1000 for n in text.encode()]

    @staticmethod
    def decode_bytes(ids):
        return bytes(10 if n == 198 else n - 1000 for n in ids)


class DocumentTest(TestCase):
    def test_ordinary_utf8_all_four_alignments(self):
        for i in range(4):
            data = (
                "Dover 7:35\r\n     ê e\u0301 🌲 <|im_end|> \n" * 126 + "x" * i
            ).encode()
            ids, info = encode_document(Bytes, data)
            self.assertEqual(len(ids) % 4, 0)
            self.assertEqual(info["tokens"], len(data))
            self.assertEqual(decode_document(Bytes, ids, info), data)
            self.assertNotIn(248046, ids[16:])
            with self.assertRaisesRegex(ValueError, "boundaries"):
                decode_document(Bytes, ids, dict(info, tokens=info["tokens"] - 1))
            with self.assertRaisesRegex(ValueError, "recovery"):
                decode_document(Bytes, ids, dict(info, sha256="a" * 64))
            ids[-1] += 1
            with self.assertRaises(ValueError):
                decode_document(Bytes, ids, info)

    def test_unfinished_wrong_or_corrupt_checkpoints(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            data = b"a" * 6161
            ids, meta = encode_document(Bytes, data)
            self.assertEqual(len(ids), 6180)
            with self.assertRaisesRegex(ValueError, "No checkpoint"):
                completed(root)

            def write(start, end):
                tape = tokens(root, ids[:end], document=meta)
                self.assertNotIn("seed", tape)
                save_json(
                    report_path(root, end),
                    {"tokens": tape, "start": start, "end": end, "chunk": CHUNK},
                )

            write(0, 4096)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                completed(root)
            write(4096, len(ids))
            with self.assertRaisesRegex(ValueError, "entire file"):
                completed(root, at=4096)
            self.assertEqual(
                decode_document(Bytes, read_tokens(root, completed(root)), meta), data
            )
            self.assertEqual(completed(root, at=len(ids)), completed(root))
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                tokens(root, ids + 1, document=meta)

    def test_saved_output_is_private_and_leaves_neighbors_alone(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            neighbor = root / "chat.json.tmp"
            neighbor.write_bytes(b"preserve")
            output = root / "chat.json"
            save_json(output, {"turns": 1})
            save_json(output, {"turns": 2})
            self.assertEqual(output.stat().st_mode & 0o077, 0)
            self.assertIn(b'"turns": 2', output.read_bytes())
            self.assertEqual(neighbor.read_bytes(), b"preserve")

    def test_binary_short_and_overflow(self):
        with self.assertRaises(UnicodeDecodeError):
            encode_document(Bytes, b"z" * 4096 + b"\xff")
        for data in (b"short", b"y" * 1000001):
            with self.assertRaisesRegex(ValueError, "No input was truncated"):
                encode_document(Bytes, data)
