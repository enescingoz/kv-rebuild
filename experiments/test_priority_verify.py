"""Check weighted drafts, exact tree commits, independent controls and buffer ownership."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from continuation_reference import PrivateTail, advance
from dense_reference import raw
from experiment import encode
from fused_metal import pair_attention, weighted_draft
from grouped_metal import check_backend
from kv_rebuild import Session
from priority_cache import priority_sample
from priority_verify import PrimedHeads, PriorityReader, propose_tree


class ControlRejection(unittest.TestCase):
    def test_extended_anchor_fails_on_mismatched_inputs_or_values(self):
        from copy import deepcopy

        from continuation_reference import (
            EXTENDED_PROMPTS,
            EXTENDED_STEPS,
            audit_extended,
        )
        from decode_reference import STEPS

        metadata = {
            "identity": 1,
            "build_sha256": "a",
            "manifest_sha256": "b",
            "packed_bytes": 19,
        }
        first = {"prompt_sha256": "c", "prompt_tokens": 1}
        scores = [
            {"token": j, "hidden_sha256": "x", "logits_sha256": "y"}
            for j in range(EXTENDED_STEPS)
        ]
        reference = {**metadata, **first, "scores": deepcopy(scores[:STEPS])}
        report = {
            **metadata,
            "cases": [
                {**first, "prompt": i, "scores": deepcopy(scores)}
                for i in range(len(EXTENDED_PROMPTS))
            ],
        }
        audit_extended(report, reference)
        for field in ("token", "hidden_sha256", "logits_sha256"):
            changed = deepcopy(report)
            changed["cases"][0]["scores"][STEPS - 1][field] = None
            with self.assertRaises(ValueError):
                audit_extended(changed, reference)
        for field in metadata:
            with self.assertRaises(ValueError):
                audit_extended({**report, field: None}, reference)
        changed = deepcopy(report)
        changed["cases"][1]["scores"].pop()
        with self.assertRaises(ValueError):
            audit_extended(changed, reference)

    def test_stop_requires_every_score_up_to_first_verified_end(self):
        import json
        from copy import deepcopy

        from priority_trial import EOS, RUNS, TOKENS, until_stop, validate

        reference = json.loads((RUNS / f"dynamic/extended-{TOKENS}.json").read_bytes())
        report = json.loads(
            (RUNS / f"dynamic/tile-extended-{TOKENS}.json").read_bytes()
        )
        report["stop_id"] = EOS
        with self.assertRaises(ValueError):
            validate(report, reference)
        for row in report["cases"]:
            row["scores"] = until_stop(row["scores"], EOS)
        validate(report, reference)
        self.assertEqual([len(c["scores"]) for c in report["cases"]], [7, 3, 9, 7])
        for key in ("token", "logits_sha256", "hidden_sha256"):
            damaged = deepcopy(report)
            damaged["cases"][0]["scores"][-1][key] = None
            with self.assertRaises(ValueError):
                validate(damaged, reference)
        with self.assertRaises(ValueError):
            validate({**report, "stop_id": 0}, reference)
        report["cases"][0]["scores"].pop()
        with self.assertRaises(ValueError):
            validate(report, reference)

    def test_request_controls_detect_missing_rows_and_false_stops(self):
        import json
        from copy import deepcopy

        from priority_trial import EOS, RUNS, TOKENS, validate

        for suite in ("requests", "requests32"):
            ref = json.loads(
                (RUNS / f"dynamic/{suite}-stock-{TOKENS}.json").read_bytes()
            )
            r = json.loads(
                (RUNS / f"dynamic/{suite}-overlap-{TOKENS}.json").read_bytes()
            )
            validate(r, ref)
            for kind in ("stop", "missing", "active", "extra", "read", "position"):
                bad = deepcopy(ref)
                if kind == "stop":
                    bad["cases"][1]["scores"][0]["token"] = EOS
                elif kind == "missing":
                    bad["cases"][-2]["scores"].pop()
                elif kind == "active":
                    bad["active"][-1].append(0)
                elif kind == "read":
                    bad["packed_read"] -= 1
                elif kind == "position":
                    bad["cases"][-1]["prompt"] -= 1
                else:
                    bad["cases"][-1]["scores"].append(bad["cases"][0]["scores"][0])
                with self.assertRaises(ValueError):
                    validate(r, bad)
            with self.assertRaises(ValueError):
                validate({**r, "stop_id": None}, ref)
            with self.assertRaises(ValueError):
                validate({**r, "cases": r["cases"][1:]}, ref)
            with self.assertRaises(ValueError):
                validate(
                    {
                        **r,
                        "suite": "requests" if suite == "requests32" else "requests32",
                    },
                    ref,
                )
            for name in ("hidden_sha256", "logits_sha256", "token"):
                bad = deepcopy(r)
                bad["cases"][-1]["scores"][-1][name] = None
                with self.assertRaises(ValueError):
                    validate(bad, ref)


class Search(unittest.TestCase):
    def test_heap_is_causal(self):
        seen = []

        def guess(tail, token):
            seen.append(tail + [token])
            return [token + 1, token + 2], [-0.2, -0.3], tail + [token]

        nodes = propose_tree(4, [], guess, 3, 5)
        self.assertEqual(nodes, [(-1, [4]), (0, [5]), (0, [6]), (1, [6]), (1, [7])])
        self.assertEqual(seen, [[4], [4, 5], [4, 6]])
        self.assertEqual(propose_tree(4, [], guess, 1, 9), [(-1, [4])])

    def test_prune_predicted_stop_after_its_parent(self):
        seen = []

        def guess(tail, token):
            seen.append(token)
            return [token + 1, token + 20], [-0.05, -3.0], tail + [token]

        self.assertEqual(
            propose_tree(4, [], guess, 13, 8, stop_ids={7}),
            [(-1, [4]), (0, [5]), (1, [6])],
        )
        self.assertEqual(seen, [4, 5, 6])
        self.assertEqual(propose_tree(4, [], guess, 13, 8, stop_ids={5}), [(-1, [4])])

    def test_group_cut_preserves_priorities(self):
        rng = np.random.default_rng(8814)
        for n, b in [(5000, 1500), (2**19, 512)]:
            a = rng.uniform(0, 1, n).astype(np.float32)
            u = rng.uniform(0, 1, n).astype(np.float32)
            ids, bias = priority_sample(mx.array(a), mx.array(u), b + 128)
            p = np.sqrt(a + 0.001 / n)
            priority = p / u
            order = np.argsort(-priority)
            retained = np.sort(order[:b])
            expected = np.r_[np.arange(64), retained + 64, np.arange(n + 64, n + 128)]
            np.testing.assert_array_equal(ids, expected)
            correction = np.log(np.maximum(1, priority[order[b]] / p[retained]))
            np.testing.assert_allclose(
                bias, np.r_[np.zeros(64), correction, np.zeros(64)], atol=2e-6
            )
        for k in (128, n + 129):
            with self.assertRaises(ValueError):
                priority_sample(mx.array(a), mx.array(u), k)

    def test_scratch_shared_only_until_verification(self):
        class Archive:
            size = 4096

            def __init__(self):
                self.loads = []

            def read_pair(self, layer, head, k, v):
                self.loads.append((layer, head))
                k[:] = bytes([2 * layer + head]) * len(k)
                v[:] = bytes([2 * layer + head + 10]) * len(v)

        archive = Archive()
        with PrimedHeads(4096) as slab:
            heads = slab.prime(archive, 4096)
            self.assertEqual(archive.loads, [(0, 0), (0, 1)])
            self.assertEqual(heads[1][0].view(mx.uint16)[0, 0].item(), 257)
            with self.assertRaises(RuntimeError):
                slab.prime(archive, 4096)
            with self.assertRaises(ValueError):
                slab.load(archive, 0, 1, 4096)
            for i in range(56):
                slab.load(archive, i // 2, i % 2, 4096)
                self.assertEqual(slab.live.buffers[0][0], i)
        self.assertEqual(archive.loads, [divmod(i, 2) for i in range(56)])

    def test_tail_does_not_expose_stale_rows(self):
        cache = PrivateTail(6)
        cache.work = [mx.full((1, 2, 12, 128), 65535, mx.uint16) for _ in range(2)]
        k = mx.ones((1, 2, 2, 128), mx.bfloat16)
        pair = cache.update_and_fetch(k, -k)
        self.assertEqual(pair[0].shape, (1, 2, 8, 128))
        for buf in cache.work:
            np.asarray(buf)[:, :, 6:] = 1234
        z = k[:, :, :1] + 1
        pair = cache.update_and_fetch(z, -z)
        self.assertEqual(pair[1][0, 1, 6:, 0].tolist(), [-1, -1, -2])


class Attention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            check_backend()
        except RuntimeError as e:
            raise unittest.SkipTest(str(e)) from e

    def test_bias_does_not_reweight_tail(self):
        n = 4096
        q = mx.zeros((1, 12, 128), mx.bfloat16)
        hist = tuple(mx.zeros((1, 2, n, 128), mx.bfloat16) for _ in range(2))
        tail = (
            mx.zeros((1, 2, 1, 128), mx.bfloat16),
            mx.ones((1, 2, 1, 128), mx.bfloat16),
        )
        bias = mx.zeros((1, 2, n), mx.float32)
        np.testing.assert_array_equal(
            raw(pair_attention(q, hist, tail)), raw(weighted_draft(q, hist, tail, bias))
        )
        scaled = weighted_draft(q, hist, tail, bias - 100)
        self.assertTrue(mx.all(scaled == 1).item())
        with self.assertRaises(ValueError):
            weighted_draft(q, hist, tail, bias[:, :, :-1])

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Needs local Qwen")
    def test_real_rollback_and_independent_suffixes(self):
        from dense_archive import cache_file
        from unified_head import read_into

        with tempfile.TemporaryDirectory() as tmp:
            s = Session(mode="stock")
            s.ingest_ids(
                encode(s.tok, "Museum inventory. Moving notes and books. " * 800)[:4096]
            )
            s.save_session(Path(tmp) / "test")
            prompts = [encode(s.tok, q) for q in ("On Wednesday", "What was moved?")]
            stock = [s.generate(q, 6, False)[0] for q in prompts]
            archive = s.archive

            def read_pair(i, h, k, v):
                for key, buf in zip("kv", (k, v), strict=True):
                    with cache_file(archive.root, i, key).open("rb") as f:
                        f.seek(h * archive.size * 256)
                        read_into(f, buf)
                        archive.bytes_read += len(buf)

            archive.read_pair = read_pair
            caches = [[PrivateTail(archive.size) for _ in range(28)] for _ in prompts]
            row = advance(archive, caches, prompts)
            self.assertEqual([z["token"] for z in row], [z[0] for z in stock])
            second = advance(archive, caches, [[z[0]] for z in stock])
            self.assertEqual([z["token"] for z in second], [z[1] for z in stock])
            reader = PriorityReader(archive, s.net)
            first = reader.generate(prompts[0], 6, width=1)
            emitted = []

            def wrong(*args):
                return [0 if stock[0][len(emitted)] else 1], [0.0], args[3]

            with patch("priority_verify.forecast", side_effect=wrong):
                trial = reader.generate(
                    prompts[0], 6, width=3, on_tokens=emitted.extend
                )
            self.assertEqual(emitted, stock[0])
            self.assertEqual(trial["scores"], first["scores"])
            self.assertEqual(first["scores"][:2], [row[0], second[0]])
            self.assertEqual(trial["decoded_bytes"], 4096 * 28672 * 6)
            # Make every draft predict a stop that the full decoder never selects.
            bad_stop = next(i for i in range(10) if i not in stock[0])
            recovered = []
            with patch(
                "priority_verify.forecast", return_value=([bad_stop], [0.0], None)
            ):
                repaired = reader.generate(
                    prompts[0],
                    6,
                    width=3,
                    on_tokens=recovered.extend,
                    stop_ids={bad_stop},
                )
            self.assertEqual(recovered, stock[0])
            self.assertEqual(repaired["scores"], first["scores"])
            self.assertEqual(
                [r["forecasts"] for r in repaired["rounds"]], [1, 1, 1, 1, 0]
            )
            self.assertEqual(
                len(reader.generate(prompts[1], 6, stop_ids={stock[1][0]})["scores"]), 1
            )
            normal = reader.generate(prompts[1], 6, width=4, fan=2)
            self.assertEqual([r["token"] for r in normal["scores"]], stock[1])
            self.assertEqual(normal["scores"][:2], [row[1], second[1]])
