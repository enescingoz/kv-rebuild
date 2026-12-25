"""Recompute coverage and read budgets from raw dense build and fork records."""

import unittest

from dense_reference import BLOCK, CONTEXT, digest
from native import BYTES_PER_POSITION, LAYERS

from .test_dense_results import ROOT, peak, report


class StagedResults(unittest.TestCase):
    def test_native_is_only_an_anchor_for_the_extrapolation(self):
        stock = report("native-reference")
        for name, n in (("staged-native", CONTEXT), ("million-build", 8 * CONTEXT)):
            b = report(name)
            self.assertEqual(b["identity"]["tokens"], n)
            self.assertEqual(b["extrapolated"], n > CONTEXT)
            self.assertEqual(
                b["reference_sha256"], digest(ROOT / "native-reference.json")
            )
            self.assertEqual(len(b["layers"]), LAYERS)
            self.assertTrue(all(r["native_prefix_verified"] for r in b["layers"]))
            self.assertEqual(b["native_blocks_exact"], CONTEXT // BLOCK)
            self.assertEqual(b["kv_file_bytes"], n * BYTES_PER_POSITION)
            self.assertEqual(b["suffix_blocks"][str(CONTEXT)], stock["blocks"][-1])
            self.assertLess(peak(name), 5_000_000_000)
        self.assertEqual(
            [r["kv_sha256"] for r in report("staged-native")["layers"]],
            stock["layer_sha256"],
        )

    def test_reopen_original_suffixes_and_prompts(self):
        stock = report("native-reference")
        for build, read in (
            ("staged-native", "staged-native-fork"),
            ("million-build", "million-fork"),
            ("million-build", "million-mapped"),
        ):
            raw = report(build)
            results = report(read)
            self.assertEqual(results["build_sha256"], digest(ROOT / (build + ".json")))
            self.assertEqual(
                len(results["checks"]), raw["identity"]["tokens"] // CONTEXT
            )
            for record in results["checks"]:
                self.assertEqual(
                    record["actual"], raw["suffix_blocks"][str(record["end"])]
                )
                self.assertEqual(
                    record["read_bytes"], (record["end"] - BLOCK) * BYTES_PER_POSITION
                )
            for branch in results["queries"]:
                if branch["prefix"] < CONTEXT:
                    match = next(
                        q
                        for q in stock["branches"]
                        if q["prefix"] == branch["prefix"]
                        and q["question"] == branch["question"]
                    )
                    self.assertEqual(branch["scores"], match["scores"])
                else:
                    self.assertIsNone(branch["verification"])

    def test_shared_reads_and_predictions(self):
        for name, ref, group, expected in (
            ("native", "native-reference", "branches", 15),
            ("million", "million-fork", "queries", 6),
        ):
            b = report(name + "-batch")
            source = report(ref)[group]
            self.assertEqual(len(source), expected)
            self.assertEqual(
                b["individual_read_bytes"],
                sum(
                    q["prefix"] * len(q["scores"]) * BYTES_PER_POSITION for q in source
                ),
            )
            self.assertEqual(
                b["read_bytes"],
                max(q["prefix"] for q in source) * 4 * BYTES_PER_POSITION,
            )
            self.assertLess(peak(name + "-batch"), 5_000_000_000)
            for q, actual in zip(source, b["branches"], strict=True):
                self.assertEqual(q["scores"], actual["scores"])
                self.assertEqual(q["prefix"], actual["prefix"])
                self.assertEqual(q["question"], actual["question"])
        for ref, q in zip(
            report("native-reference")["branches"],
            report("native-serial")["branches"],
            strict=True,
        ):
            self.assertEqual(ref["scores"], q["scores"])

    def test_append_only_extends_the_parent(self):
        for name, base, n, overlap in [
            ("extension-control", "staged-native", 4096, 1024),
            ("million-extension", "million-build", CONTEXT, 8192),
        ]:
            record = report(name)
            parent = report(base)
            old = parent["identity"]["tokens"]
            self.assertEqual(record["base_identity"], parent["identity"])
            self.assertEqual(
                record["appended"]["parent_sha256"], digest(ROOT / (base + ".json"))
            )
            self.assertEqual(record["appended"]["tokens"], n)
            self.assertEqual(record["checked_overlap"], overlap)
            self.assertEqual(record["extended_tokens"], old + n)
            self.assertEqual(record["append_kv_bytes"], n * BYTES_PER_POSITION)
            self.assertEqual(record["overlap_end"], parent["suffix_blocks"][str(old)])
            self.assertEqual(len(record["layers"]), LAYERS)
            self.assertTrue(all(r["overlap_exact"] for r in record["layers"]))
            self.assertEqual(record["suffix"], record["reopened"])
            self.assertLess(peak(name), 5_000_000_000)
            self.assertTrue(record["extrapolated"])

    def test_draft_acceptance_requires_contiguous_agreement(self):
        for name, ref, group in [
            ("native", "native-reference", "branches"),
            ("million", "million-fork", "queries"),
        ]:
            run = report(name + "-draft")
            self.assertEqual(run["reference_sha256"], digest(ROOT / (ref + ".json")))
            self.assertTrue(run["passed"])
            for row, expected in zip(run["branches"], report(ref)[group], strict=True):
                for field in ("prefix", "question", "scores"):
                    self.assertEqual(row[field], expected[field])
                accepted = 0
                for t, score in zip(row["draft"], expected["scores"][:-1], strict=True):
                    if t != score["token"]:
                        break
                    accepted += 1
                self.assertEqual(row["accepted"], accepted)
                one = row["prefix"] * BYTES_PER_POSITION
                self.assertEqual(row["serial_bytes"], one * len(row["scores"]))
                self.assertEqual(
                    row["read_bytes"], row["serial_bytes"] - one * accepted
                )
            for key in ("read_bytes", "serial_bytes", "accepted"):
                self.assertEqual(run[key], sum(s[key] for s in run["branches"]))
            self.assertEqual(
                run["drafted"], sum(len(s["draft"]) for s in run["branches"])
            )

    def test_contiguous_mappings_preserve_every_observed_score(self):
        plain = report("million-fork")
        mapped = report("million-mapped")
        self.assertTrue(mapped["mapped"])
        self.assertEqual(plain["identity"], mapped["identity"])
        for left, right in zip(plain["queries"], mapped["queries"], strict=True):
            for key in ("prefix", "question", "read_bytes", "scores"):
                self.assertEqual(left[key], right[key])
        self.assertLess(peak("million-mapped"), 5_000_000_000)
        self.assertGreater(peak("million-fork"), 5_000_000_000)

    def test_one_head_per_read_keeps_exact_dense_scores(self):
        for name, target, field in (
            ("native-heads", "native-reference", "branches"),
            ("native-single", "native-reference", "branches"),
            ("million-heads", "million-fork", "queries"),
            ("million-single", "million-fork", "queries"),
        ):
            test = report(name)
            expected = report(target)
            self.assertTrue(test["split_heads"])
            self.assertEqual(
                test["reference_sha256"], digest(ROOT / (target + ".json"))
            )
            self.assertEqual(test["identity"], expected["identity"])
            self.assertLess(peak(name), 5_000_000_000)
            for actual, prior in zip(test["branches"], expected[field], strict=True):
                for key in ("prefix", "question", "scores"):
                    self.assertEqual(actual[key], prior[key])
            lengths = [q["prefix"] * len(q["scores"]) for q in expected[field]]
            expected_positions = sum(lengths) if test.get("serial") else max(lengths)
            self.assertEqual(
                test["read_bytes"], expected_positions * BYTES_PER_POSITION
            )
