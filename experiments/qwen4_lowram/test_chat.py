"""CPU-only checks on input continuity, UTF-8 streaming and full-cache transcripts."""

import json
import unittest
from pathlib import Path

from .audit import compare_predictions
from .turns import Stream, input_hash, turn_input

ROOT = Path(__file__).resolve().parents[2] / "runs/qwen4"


class Toy:
    @staticmethod
    def encode_ordinary(s):
        return list(s.encode())

    @staticmethod
    def decode_single_token_bytes(token):
        return bytes([token])


class ChatTest(unittest.TestCase):
    def test_cutoff_consumes_the_last_token_once(self):
        enc = Toy()
        template = [248046, 198, 248045, 74455, 198, 248068, 248069]
        first = turn_input(enc, "go")
        self.assertEqual(first, [10, 103, 111] + template)
        resumed = [248046, 198, 248045, 846, 198, 103, 111] + template
        self.assertEqual(turn_input(enc, "go", 248046), resumed)
        self.assertEqual(turn_input(enc, "go", 248044), resumed)
        self.assertEqual(turn_input(enc, "go", 445), [445] + resumed)
        self.assertNotEqual(input_hash(first), input_hash(resumed))
        with self.assertRaises(ValueError):
            turn_input(enc, " ")

    def test_utf8(self):
        pieces = []
        s = Stream(Toy(), pieces.append)
        for byte in "cafè 🔔".encode():
            s(byte)
        self.assertEqual("".join(pieces), "cafè 🔔")
        s(0xC3)
        self.assertEqual("".join(pieces), "cafè 🔔")
        s.finish()
        self.assertEqual("".join(pieces), "cafè 🔔�")

    def test_checked_turns(self):
        path = ROOT / "65536/chat"
        candidate, reference, audit = [
            json.loads((path / (k + ".json")).read_bytes())
            for k in ("query", "reference", "audit")
        ]
        self.assertEqual(
            compare_predictions(candidate, reference), audit["continuation"]
        )
        self.assertEqual(
            [r["answer"] for r in candidate["results"]],
            ["**Portland**", "Coral", "PORTLAND"],
        )
        self.assertEqual(audit["continuation"]["predictions"], 10)
        self.assertTrue(candidate["session"])
        self.assertEqual(candidate["index"], "audit")
        for field, value in (
            ("start", 65536),
            ("input_count", 0),
            ("answer", "Paris"),
            ("input_sha256", "a" * 64),
        ):
            changed = json.loads((path / "query.json").read_bytes())
            changed["results"][1][field] = value
            with self.assertRaises(ValueError):
                compare_predictions(changed, reference)
        with self.assertRaisesRegex(ValueError, "Mismatched session"):
            compare_predictions({**candidate, "session": False}, reference)
