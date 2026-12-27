"""Negative controls for greedy branch selection and physical cache ownership."""

import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from branch_trial import RUNS, TOKENS, validate
from branch_verify import BranchReader, choose
from dense_reference import digest


class BranchTests(unittest.TestCase):
    def test_commit_only_reachable_branch(self):
        nodes = [(-1, [7]), (0, [4]), (0, [5]), (1, [8]), (2, [8])]
        fake = SimpleNamespace(norm=lambda x: x)
        # Equal token labels under distinct parents cannot share an output state.
        with patch("branch_verify.measure", side_effect=lambda model, x: {"token": x}):
            scores, chosen = choose(fake, [5, 8, 8, 1, 6], nodes)
            self.assertEqual((chosen, [x["token"] for x in scores]), (4, [5, 8, 6]))
            for bad in ([(0, [9])], [(-1, [])], nodes + [(0, [5])], nodes + [(5, [1])]):
                with self.assertRaises(ValueError):
                    choose(fake, [0] * len(bad), bad)

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires Qwen")
    def test_rejected_sibling_cannot_leak(self):
        from experiment import encode
        from kv_rebuild import Session

        with tempfile.TemporaryDirectory() as tmp:
            s = Session(mode="stock")
            s.ingest_ids(encode(s.tok, "A private record. " * 300)[:1024])
            root = Path(tmp) / "fixture"
            s.save_session(root)
            prompt = encode(s.tok, "The city is")
            stock = s.generate(prompt, 9, False)[0]
            del s
            s = Session(mode="exact").open(root)
            reader = BranchReader(s.archive, s.net, layers=s.net.layers)
            control = reader.generate(prompt, 9, depth=0)
            self.assertEqual([x["token"] for x in control["scores"]], stock)
            # Intentionally put the right next token in the second branch and a
            # wrong token at the same depth in its sibling. This forced tree is
            # only used in this test, never in performance measurements.
            emitted = []

            def adversarial(cache, sparse, token, depth, breadth):
                correct = stock[len(emitted)]
                wrong = (correct + 1) % 151936
                nodes = [(0, [wrong]), (0, [correct])]
                if depth >= 2:
                    nodes.extend([(1, [0]), (2, [stock[len(emitted) + 1]])])
                return nodes

            with patch.object(reader, "draft_nodes", side_effect=adversarial):
                actual = reader.generate(
                    prompt, 9, depth=2, breadth=2, budget=256, on_tokens=emitted.extend
                )
            self.assertEqual(emitted, stock)
            self.assertEqual(actual["scores"], control["scores"])
            self.assertEqual(actual["rounds"][1]["selected"], 4)
            self.assertLess(actual["kv_bytes_read"], control["kv_bytes_read"])
            replay = reader.generate(prompt, 9, depth=3, breadth=2, budget=256)
            self.assertEqual(replay["scores"], control["scores"])


class Results(unittest.TestCase):
    def test_accepted_paths_match_frozen_greedy(self):
        for n in (65536, 130560, TOKENS):
            self.check_trace(n, "branch", 5_000_000_000)

    def test_grouped_matches_one_row_reference(self):
        for n in (65536, 130560, TOKENS):
            self.check_trace(n, "grouped", 7_000_000_000)

    def check_trace(self, n, variant, limit):
        d = json.loads((RUNS / f"dynamic/{variant}-{n}.json").read_bytes())
        if variant == "grouped":
            self.assertEqual(d["method"], "grouped_metal")
            self.assertEqual(
                (d["depth"], d["width"], d["rows"], d["resident_layers"]),
                (2, 7, 12288, 28),
            )
            other = json.loads((RUNS / f"dynamic/branch-{n}.json").read_bytes())
            self.assertEqual(d["scores"], other["scores"])
        self.assertLess(d["peak_bytes"], limit)
        ref = RUNS / (
            f"dynamic/reference-{n}.json"
            if n == TOKENS
            else f"reader/parity-stock-{n}.json"
        )
        self.assertEqual(digest(ref), d["reference_sha256"])
        original = json.loads(ref.read_bytes())
        validate(d, original)
        for field in ("token", "logits_sha256"):
            fake = deepcopy(d)
            fake["scores"][-1][field] = None
            with self.assertRaises(ValueError):
                validate(fake, original)
        self.assertEqual(len(d["scores"]), 32)
        self.assertEqual(d["tokens"], n)
        self.assertEqual(d["first_s"], d["rounds"][0]["emitted_s"])
        self.assertAlmostEqual(d["decode_tps"], 31 / (d["total_s"] - d["first_s"]))
        self.assertAlmostEqual(d["end_to_end_tps"], 32 / d["total_s"])
        scans = len(d["rounds"])
        self.assertEqual(d["decoded_bytes"], scans * n * 28672)
        self.assertEqual(d["kv_bytes_read"], scans * d.get("packed_bytes", n * 28672))
        pos = 0
        renewed = 0
        for j, r in enumerate(d["rounds"]):
            edges = {}
            for i, (parent, tok) in enumerate(r["nodes"], 1):
                self.assertTrue(0 <= parent < i)
                self.assertNotIn((parent, tok), edges)
                edges[parent, tok] = i
            idx = 0
            start = pos
            while True:
                expected = d["scores"][pos]["token"]
                pos += 1
                if (idx, expected) not in edges:
                    break
                idx = edges[idx, expected]
            self.assertEqual(r["released"], pos - start)
            self.assertEqual(r["selected"], idx)
            if r["nodes"]:
                prev = d["rounds"][j - 1]
                self.assertEqual(len(prev["rows_sha256"]), 64)
                if prev.get("new_rows", 0) > 0:
                    renewed += 1
                    self.assertNotEqual(
                        prev["rows_sha256"], d["rounds"][j - 2]["rows_sha256"]
                    )
        self.assertEqual(pos, 32)
        self.assertGreater(renewed, 0)
