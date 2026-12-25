"""Approximate cache selection must never determine the verified answer."""

import unittest
from types import SimpleNamespace

import mlx.core as mx

from guided_draft import advance, select


class GuidedTests(unittest.TestCase):
    def test_copied_rows_in_position_order(self):
        with mx.stream(mx.cpu):
            keys = mx.array([[1, 2], [5, 6], [11, 10], [0, 7]], dtype=mx.bfloat16)
            values = keys + 1
            source = SimpleNamespace(
                available=4,
                arrays=[x[None, None].view(mx.uint16) for x in (keys, values)],
            )
            q = mx.array([[[[0, 1], [1, 0]]] * 6], dtype=mx.bfloat16)
            k, v = select(source, q, 4, 2)
            self.assertEqual(k.tolist(), [[5, 6], [11, 10]])
            self.assertEqual(v.tolist(), [[6, 7], [12, 11]])
            for a in source.arrays:
                buf = memoryview(a).cast("B")
                buf[:] = bytes(len(buf))
            self.assertEqual(v.tolist(), [[6, 7], [12, 11]])
            with self.assertRaises(ValueError):
                select(source, q, 4, 5)

    def test_discard_every_dependent_state(self):
        with mx.stream(mx.cpu):
            for guesses, keep in (([42, 11], 1), ([7, 42], 2), ([7, 11], 3)):
                rows = mx.arange(8).reshape(1, 1, 8, 1)
                c = SimpleNamespace(offset=108, prefix=100, tail=(rows, rows))
                scores = [{"token": x} for x in (7, 11, 99)]
                result = advance([c], 5, scores, guesses)
                self.assertEqual(result, scores[:keep])
                self.assertEqual(c.offset, 105 + keep)
                self.assertEqual(c.tail[0].shape[2], 5 + keep)
                self.assertEqual(c.tail[1].reshape(-1).tolist(), list(range(5 + keep)))
                with self.assertRaises(ValueError):
                    advance([c], 1, scores, guesses)


class ContinuationTests(unittest.TestCase):
    def test_compare_after_live_generation(self):
        from guided_continuation import compare, trace

        outputs = [
            {
                "token": x,
                "logits_elements": 5,
                "hidden_elements": 1,
                "logits_sha256": "a",
            }
            for x in (19, 4, 82, 3)
        ]
        reads = {
            "scans": 3,
            "rounds": [{"drafted": 2, "accepted": 0}, {"drafted": 1, "accepted": 1}],
        }
        self.assertEqual(trace([41, 73], outputs), [[41, 73], [19], [4], [82]])
        self.assertTrue(compare(outputs, outputs, reads)["passed"])
        changed = outputs[:3] + [dict(outputs[-1], logits_sha256="b")]
        check = compare(outputs, changed, reads)
        self.assertFalse(check["passed"])
        self.assertEqual(check["greedy_token_matches"], 4)
        self.assertEqual(check["first_mismatch"], 3)
        with self.assertRaises(ValueError):
            compare(outputs, outputs[:-1], reads)
        with self.assertRaises(ValueError):
            compare(outputs, outputs, dict(reads, scans=2))

    def test_unseen_prompt(self):
        import numpy as np

        from cone import Tape
        from guided_continuation import unseen

        tape = Tape.build([np.arange(4096, dtype=np.uint32)])
        a = unseen(tape, 2048)
        self.assertEqual(a, unseen(tape, 2048))
        self.assertGreaterEqual(a[0], 2048)
        self.assertEqual(a[1], list(range(a[0], a[0] + 37)))
        with self.assertRaises(ValueError):
            unseen(tape, 4096)

    def test_independent_references_before_drafting(self):
        import json
        from pathlib import Path
        from unittest.mock import patch

        from dense_reference import digest
        from guided_continuation import verified_layers

        root = Path(__file__).resolve().parents[1] / "runs"
        a = SimpleNamespace(
            build=root / "research/seg-262144.json",
            audit=root / "research/audit-262144.json",
            native=None,
            control_sha256=None,
            probe=None,
        )
        base = json.loads(a.audit.read_bytes())
        config = base["context"]

        def read_report():
            build = json.loads(a.build.read_bytes())
            return verified_layers(a, build, build["identity"], config, None)

        self.assertEqual(read_report(), (base["layer_sha256"], {}))
        a.control_sha256 = "bad"
        with self.assertRaisesRegex(ValueError, "Staged options"):
            read_report()
        a.audit = root / "overnight/million-build.json"
        a.build = root / "research/seg-1048576.json"
        a.native = root / "overnight/native-reference.json"
        with self.assertRaisesRegex(ValueError, "Pin the staged"):
            read_report()
        a.control_sha256 = digest(a.audit)
        native = json.loads(a.native.read_bytes())
        with patch("prefix_audit.prefix_identity", return_value=native["identity"]):
            with self.assertRaisesRegex(ValueError, "Need the staged"):
                read_report()
            a.probe = root / "research/probe-786432-after.json"
            with self.assertRaisesRegex(ValueError, "Different suffix"):
                read_report()
            a.probe = root / "research/probe-1048576-after.json"
            hashes, links = read_report()
            self.assertEqual(len(hashes), 28)
            self.assertEqual(links["native_sha256"], digest(a.native))
            self.assertEqual(links["probe_sha256"], digest(a.probe))
