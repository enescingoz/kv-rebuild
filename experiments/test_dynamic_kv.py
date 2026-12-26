"""Check real key-driven selection, rollback, and independent prediction parity."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from dynamic_kv import PAGE, RECENT, SINK, DynamicReader, select
from unified_head import UnifiedHead


class DynamicTests(unittest.TestCase):
    def test_query_switch_copies_distinct_kv(self):
        size = 512
        slab = UnifiedHead(size)
        data = np.zeros((size, 128), dtype=np.float32)
        data[PAGE * 2, 0] = 10
        data[PAGE * 7, 0] = -10
        for buf, x in zip(slab.buffers, [data, data + 1], strict=True):
            buf[:] = memoryview(mx.array(x).astype(mx.bfloat16)).cast("B")
        for sign, index in [(1, 2), (-1, 7)]:
            q = mx.full((1, 6, 1, 128), sign, dtype=mx.bfloat16)
            pair, pages = select(slab, q, size, 1)
            self.assertEqual(pages.tolist(), [index])
            for i, x in enumerate(pair):
                self.assertEqual(x.shape, (1, 1, SINK + PAGE + RECENT, 128))
                self.assertEqual(x[0, 0, SINK, 0].item(), sign * 10 + i)
        for buf in slab.buffers:
            buf[:] = bytes(len(buf))
        self.assertEqual(pair[1][0, 0, SINK, 0].item(), -9)
        with self.assertRaises(ValueError):
            select(slab, q, size, 100)

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires Qwen")
    def test_wrong_proposals_never_reach_next_round(self):
        from experiment import encode
        from kv_rebuild import Session

        class Wrong(DynamicReader):
            def propose(self, sparse, cache, token, count):
                return [0] * count

        with tempfile.TemporaryDirectory() as tmp:
            s = Session(mode="stock")
            s.ingest_ids(encode(s.tok, "A private record. " * 300)[:1024])
            s.save_session(Path(tmp) / "session")
            prompt = encode(s.tok, "The city is")
            expected = s.generate(prompt, 8, False)[0]
            self.assertNotIn(0, expected)
            del s
            s = Session(mode="stock").open(Path(tmp) / "session")
            reader = Wrong(s.archive, s.net, layers=s.net.layers)
            emitted = []
            result = reader.generate(
                prompt, 8, draft=3, pages=4, on_tokens=emitted.extend
            )
            self.assertEqual(emitted, expected)
            self.assertEqual([r["token"] for r in result["scores"]], expected)
            self.assertEqual(len(result["rounds"]), 8)
            self.assertTrue(any(r["draft"] for r in result["rounds"]))
            self.assertEqual(
                result["scores"], reader.generate(prompt, 8, draft=0)["scores"]
            )


class Reports(unittest.TestCase):
    def test_against_reference(self):
        from dense_reference import digest
        from native import BYTES_PER_POSITION

        runs = Path(__file__).resolve().parents[1] / "runs"
        for n in [65536, 130560, 2097152]:
            d = json.loads((runs / f"dynamic/{n}.json").read_bytes())
            self.assertEqual(d["tokens"], n)
            self.assertTrue(0 < d["peak_bytes"] < 5_000_000_000)
            packed = n == 2097152
            ref = runs / (
                "research/audit-2097152.json"
                if packed
                else f"reader/parity-stock-{n}.json"
            )
            self.assertEqual(d["reference_sha256"], digest(ref))
            frozen = json.loads(ref.read_bytes())
            if packed:
                build = runs / "research/seg-2097152.json"
                self.assertEqual(digest(build), frozen["build_sha256"])
                src = json.loads(build.read_bytes())
                self.assertTrue(frozen["passed"])
                self.assertEqual(d["input_sha256"], frozen["identity"]["input_sha256"])
                self.assertEqual(d["kv_bytes"], src["packed_bytes"])
            else:
                src = frozen
                self.assertEqual(d["input_sha256"], src["input_sha256"])
                self.assertEqual(d["kv_bytes"], n * BYTES_PER_POSITION)
            self.assertEqual(d["manifest_sha256"], src["manifest_sha256"])
            self.assertEqual(len(d["branches"]), 3 if packed else 1)
            updated = False
            scans, proposals, accepted = 0, 0, 0
            for j, branch in enumerate(d["branches"]):
                scores = branch["scores"]
                if packed:
                    self.assertEqual(scores, frozen["branches"][j]["scores"])
                else:
                    self.assertEqual(len(scores), 32)
                    self.assertEqual([x["token"] for x in scores], frozen["ids"][:32])
                    self.assertEqual(
                        [x["logits_sha256"] for x in scores], frozen["logits"][:32]
                    )
                rounds = branch["rounds"]
                self.assertFalse(rounds[0]["draft"])
                scans += len(rounds)
                proposals += sum(len(r["draft"]) for r in rounds)
                accepted += sum(r["released"] - 1 for r in rounds)
                self.assertAlmostEqual(branch["first_s"], rounds[0]["emitted_s"])
                self.assertAlmostEqual(
                    branch["decode_tps"],
                    (len(scores) - 1) / (branch["total_s"] - branch["first_s"]),
                )
                self.assertEqual(branch["kv_bytes_read"], len(rounds) * d["kv_bytes"])
                self.assertEqual(
                    branch["decoded_bytes"], len(rounds) * n * BYTES_PER_POSITION
                )
                pos = 0
                for i, row in enumerate(rounds):
                    guesses = row["draft"]
                    self.assertLessEqual(len(guesses), d["draft"])
                    k = row["released"] - 1
                    self.assertEqual(
                        guesses[:k], [x["token"] for x in scores[pos : pos + k]]
                    )
                    if k < len(guesses):
                        self.assertNotEqual(guesses[k], scores[pos + k]["token"])
                    if guesses:
                        self.assertGreater(rounds[i - 1]["draft_s"], 0)
                        self.assertEqual(len(rounds[i - 1]["pages_sha256"]), 64)
                        if i > 1 and rounds[i - 1]["new_pages"] > 0:
                            self.assertNotEqual(
                                rounds[i - 1]["pages_sha256"],
                                rounds[i - 2]["pages_sha256"],
                            )
                            updated = True
                    pos += k + 1
                self.assertEqual(pos, len(scores))
            self.assertTrue(updated)
            expected = {65536: (11, 27, 21), 130560: (11, 28, 21), 2097152: (10, 5, 2)}
            self.assertEqual((scans, proposals, accepted), expected[n])

    def test_ram_failure_retained(self):
        root = Path(__file__).resolve().parents[1] / "runs/dynamic"
        resident = json.loads((root / "2097152-resident.json").read_bytes())
        staged = json.loads((root / "2097152.json").read_bytes())
        self.assertEqual(resident["resident_layers"], 28)
        self.assertEqual(staged["resident_layers"], 20)
        self.assertGreaterEqual(resident["peak_bytes"], 5_000_000_000)
        for a, b in zip(resident["branches"], staged["branches"], strict=True):
            self.assertEqual(a["scores"], b["scores"])

    def test_matching_control(self):
        root = Path(__file__).resolve().parents[1] / "runs/dynamic"
        for n in [65536, 130560, 2097152]:
            control = json.loads((root / f"{n}-control.json").read_bytes())
            run = json.loads((root / f"{n}.json").read_bytes())
            for k in (
                "tokens",
                "manifest_sha256",
                "reference_sha256",
                "input_sha256",
                "resident_layers",
                "kv_bytes",
            ):
                self.assertEqual(control[k], run[k])
            self.assertEqual(control["draft"], 0)
            for baseline, dynamic in zip(
                control["branches"], run["branches"], strict=True
            ):
                self.assertEqual(baseline["scores"], dynamic["scores"])
                self.assertEqual(baseline["input_tokens"], dynamic["input_tokens"])
                count = len(baseline["scores"])
                self.assertEqual(len(baseline["rounds"]), count)
                self.assertTrue(
                    all(
                        r["released"] == 1 and not r["draft"]
                        for r in baseline["rounds"]
                    )
                )
                self.assertAlmostEqual(
                    baseline["decode_tps"],
                    (count - 1) / (baseline["total_s"] - baseline["first_s"]),
                )
                self.assertEqual(baseline["kv_bytes_read"], count * control["kv_bytes"])
