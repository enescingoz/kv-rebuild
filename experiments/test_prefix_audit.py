"""Negative controls for multi-length verification from a common prefix."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from full_reference import init_cache, tensor_signature
from prefix_audit import (
    check_branches,
    check_prefix,
    control_hashes,
    pinned_stage,
    prefix_identity,
    staged_endpoints,
)

RUNS = Path(__file__).resolve().parents[1] / "runs"


class PrefixAuditTests(unittest.TestCase):
    def test_original_controls_only(self):
        pilot = json.loads((RUNS / "research/audit-262144.json").read_bytes())
        info, config = pilot["identity"], pilot["context"]
        self.assertEqual(control_hashes(pilot, info, config), pilot["layer_sha256"])
        for change in [
            {"anchor_tokens": 1},
            {"independently_computed_rows": 0},
            {"anchor_sha256": "different"},
            {"passed": False},
            {"layer_sha256": pilot["layer_sha256"][:-1]},
            {"context": {**config, "rope_theta": 1}},
        ]:
            with self.assertRaises(ValueError):
                control_hashes({**pilot, **change}, info, config)
        staged = json.loads((RUNS / "overnight/million-build.json").read_bytes())
        self.assertEqual(len(control_hashes(staged, staged["identity"], config)), 28)
        staged["layers"][7]["native_prefix_verified"] = False
        with self.assertRaises(ValueError):
            control_hashes(staged, staged["identity"], config)

    def test_require_staged_parent_and_complete_zero_origin(self):
        ref = json.loads((RUNS / "overnight/million-build.json").read_bytes())
        path = RUNS / "overnight/native-reference.json"
        native = json.loads(path.read_bytes())
        with patch("prefix_audit.prefix_identity", return_value=native["identity"]):

            def validate(item, digest="matching"):
                return pinned_stage(
                    item, "matching", digest, path, ref["identity"], None
                )

            self.assertEqual(validate(ref), native)
            for change in [
                {"resumed_layers": 1},
                {"extrapolated": False},
                {"suffix_blocks": {}},
                {"reference_sha256": "wrong"},
                {"method": "unknown"},
            ]:
                with self.assertRaises(ValueError):
                    validate({**ref, **change})
            with self.assertRaises(ValueError):
                validate(ref, "wrong")

    def test_compare_all_segment_ends_before_running_model(self):
        ref = json.loads((RUNS / "overnight/million-build.json").read_bytes())
        native = json.loads((RUNS / "overnight/native-reference.json").read_bytes())
        history = json.loads((RUNS / "research/seg-786432.json").read_bytes())
        probe = json.loads((RUNS / "research/probe-786432-after.json").read_bytes())
        staged_endpoints(ref, native, history, probe)
        with self.assertRaises(ValueError):
            staged_endpoints(ref, native, history, {**probe, "suffix": {"prefix": 0}})
        history["segments"][2]["last"]["token"] += 1
        with self.assertRaises(ValueError):
            staged_endpoints(ref, native, history, probe)

    def test_million_build_matches_staged_reference(self):
        staged = json.loads((RUNS / "overnight/million-build.json").read_bytes())
        packed = json.loads((RUNS / "research/seg-1048576.json").read_bytes())
        self.assertEqual(packed["identity"], staged["identity"])
        self.assertEqual(packed["reference_sha256"], staged["reference_sha256"])
        self.assertEqual(packed["tokens_verified"], 1048576)
        self.assertEqual(packed["native_checked"], 131072)
        self.assertEqual(len(packed["segments"]), 8)
        for i, segment in enumerate(packed["segments"], 1):
            self.assertEqual(segment["end"], i * 131072)
            self.assertEqual(
                segment["last"], staged["suffix_blocks"][str(segment["end"])]
            )
        final = packed["segments"][-1]["layers"]
        self.assertEqual(len(final), 28)
        for a, b in zip(final, staged["layers"], strict=True):
            self.assertEqual(len(a["kv_sha256"]), 2)
            self.assertEqual(a["kv_sha256"], b["kv_sha256"])

    def test_only_changes_inside_the_prefix_matter(self):
        ids = np.arange(1024, dtype="<u4")
        info = {"tokens": 1024, "kv_bytes": 1024 * 28672}
        a = prefix_identity(info, ids, 512)
        ids[512] += 1
        self.assertEqual(prefix_identity(info, ids, 512), a)
        ids[511] += 1
        self.assertNotEqual(prefix_identity(info, ids, 512), a)
        for n in (0, 511, 1536):
            with self.assertRaises(ValueError):
                prefix_identity(info, ids, n)

    def test_later_writes_leave_shorter_histories_intact(self):
        cache = init_cache(0, 512, 0, None, None)
        cache.offset = 512
        shorter = [tensor_signature(x, 128) for x in (cache.keys, cache.values)]

        def step(block, store, private):
            for x in private:
                kv = mx.ones((1, 2, x.shape[1], 128), dtype=mx.bfloat16)
                store.update_and_fetch(kv, kv)
                mx.eval(store.keys, store.values)

        with patch("prefix_audit.pass_rows", side_effect=step):
            prompts = [[mx.zeros((1, 5)), mx.zeros((1, 1))], [mx.zeros((1, 8))]]
            check_branches(None, cache, 512, prompts)
            self.assertEqual(cache.offset, 512)
            check_prefix(cache, 128, shorter)
            check_branches(None, cache, 128, prompts)
            self.assertEqual(cache.offset, 128)
            with self.assertRaisesRegex(ValueError, "descending"):
                check_prefix(cache, 512, shorter)
            with self.assertRaisesRegex(ValueError, "digest"):
                check_prefix(cache, 128, [shorter[0], "changed"])
        with (
            patch("prefix_audit.pass_rows"),
            self.assertRaisesRegex(ValueError, "ending"),
        ):
            check_branches(None, cache, 128, prompts)
