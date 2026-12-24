"""Run the branch scheduler with fake independent next-token predictors."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from dense_reference import BLOCK, digest
from joined_batch import generate, verify
from native import BYTES_PER_POSITION, LAYERS


class JointTest(unittest.TestCase):
    def setUp(self):
        self.archive = SimpleNamespace(
            size=2048, packed_bytes=3000, packed_read=0, bytes_read=0
        )
        self.workspace = SimpleNamespace(compared=0)
        self.calls = []
        self.last = {"token": 99}

    def fake(self, path, output, slab, caches, inputs, *, scratch):
        a = slab.archive
        a.packed_read += a.packed_bytes
        a.bytes_read += a.size * BYTES_PER_POSITION
        self.assertEqual(
            len({id(c) for branch in caches for c in branch}), len(inputs) * LAYERS
        )
        ids = [id(cache[0]) for cache in caches]
        if self.calls:
            self.assertEqual(ids, self.calls[0][0][:-1])
        else:
            self.assertEqual(caches[-1][0].prefix, a.size - BLOCK)
            self.assertEqual(len(inputs[-1]), BLOCK)
            scratch.compared = BLOCK * BYTES_PER_POSITION
        self.calls.append((ids, inputs))
        return [{"token": row[-1] + 1} for row in inputs]

    def run_batch(self):
        return generate(
            None,
            None,
            self.archive,
            self.workspace,
            {2: [2], 0: [7, 8, 3], 1: [0, 4]},
            [98] * BLOCK,
            4,
            self.last,
            self.fake,
        )

    def test_options(self):
        rows, times = self.run_batch()
        self.assertEqual([x["question"] for x in rows], [0, 1, 2])
        self.assertEqual([x["scores"][-1]["token"] for x in rows], [7, 8, 6])
        self.assertEqual(len(times), 4)
        self.assertEqual(self.calls[1][1], [[3], [4], [5]])
        self.assertEqual(self.archive.packed_read, 12000)

    def test_bad_replay(self):
        self.last = {"token": 23}
        with self.assertRaisesRegex(ValueError, "replay"):
            self.run_batch()
        self.assertEqual(len(self.calls), 1)

    def test_scan_accounting(self):
        self.archive.bytes_read = 1
        with self.assertRaisesRegex(ValueError, "one verified pass"):
            self.run_batch()

    def test_independent_audit(self):
        root = Path(__file__).resolve().parents[1] / "runs" / "research"
        src = root / "seg-262144.json"
        report = json.loads(src.read_bytes())
        audit = json.loads((root / "audit-262144.json").read_bytes())
        rows = deepcopy(audit["branches"])

        def check():
            verify(
                audit, report, digest(src), report["identity"], audit["context"], rows
            )

        check()
        rows[0]["scores"][-1]["token"] += 1
        with self.assertRaises(ValueError):
            check()
        rows[0]["scores"][-1]["token"] -= 1
        audit["anchor_tokens"] = BLOCK
        with self.assertRaises(ValueError):
            check()
