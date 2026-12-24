"""Audit published dense measurements without loading the model or private KV files."""

import json
import unittest
from pathlib import Path

from dense_reference import BLOCK, CONTEXT, digest
from native import BYTES_PER_POSITION, LAYERS

ROOT = Path(__file__).resolve().parents[1] / "runs" / "overnight"


def report(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def peak(name):
    return int((ROOT / (name + ".time")).read_text().splitlines()[-1].split()[0])


class DenseComparisons(unittest.TestCase):
    def test_same_stock_chain_and_queries(self):
        stock = report("native-reference")
        build = report("native-build")
        fork = report("native-fork")
        self.assertEqual(stock["identity"]["tokens"], CONTEXT)
        self.assertEqual(len(stock["branches"]), 15)
        for ref in (build, fork):
            self.assertEqual(
                ref["reference_sha256"], digest(ROOT / "native-reference.json")
            )
            self.assertEqual(ref["identity"], stock["identity"])
            self.assertTrue(ref["passed"])
        self.assertEqual(build["blocks"]["matches"], CONTEXT // BLOCK)
        self.assertEqual(build["layers"]["matches"], LAYERS)
        for x, y in zip(fork["branches"], stock["branches"], strict=True):
            self.assertEqual((x["prefix"], x["question"]), (y["prefix"], y["question"]))
            self.assertEqual(x["scores"], y["scores"])
            self.assertEqual(
                x["read_bytes"], x["prefix"] * BYTES_PER_POSITION * len(x["scores"])
            )
        self.assertEqual(
            sum(r["read_bytes"] for r in fork["branches"]), fork["read_bytes"]
        )
        self.assertLess(peak("native-build"), 5_000_000_000)

    def test_value_reuse(self):
        sharing = report("shared-values")
        self.assertEqual(
            sharing["reference_sha256"], digest(ROOT / "native-reference.json")
        )
        first, *rest = sharing["layers"]
        self.assertEqual(len(rest), LAYERS - 1)
        self.assertEqual(first["identical_vectors"], first["repeated_tokens"])
        self.assertTrue(all(x["identical_vectors"] == 0 for x in rest))

    def test_first_layer_needs_an_independent_reference(self):
        for name in ("aligned-dictionary", "aligned-gather", "layer-dictionary"):
            data = report(name)
            aligned = name.startswith("aligned")
            control = "aligned-full" if aligned else "layer-full"
            self.assertEqual(data["layers_tested"], 1)
            self.assertEqual(data["control_sha256"], digest(ROOT / (control + ".json")))
            self.assertEqual(data["rows"][-1]["n"], 4194304)
            self.assertEqual(len(data["rows"]), 6)
            for x, y in zip(data["rows"], report(control)["rows"], strict=True):
                self.assertEqual(x["n"], y["n"])
                self.assertEqual(x["kv_sha256"], y["kv_sha256"])
                self.assertTrue(x["kv_exact"])
                if x["n"] >= CONTEXT:
                    self.assertEqual(x["native_prefix_kv_exact"], aligned)
                    self.assertEqual(y["native_prefix_kv_exact"], aligned)
                for w, o in y["outputs"].items():
                    self.assertEqual(o["hidden"], x["outputs"][w]["hidden"])
                    if aligned:
                        self.assertTrue(o["suffix_kv_matches_projected"])
        self.assertLess(peak("aligned-gather"), 5_000_000_000)

    def test_attention_gap_uses_identical_stock_positions(self):
        base = report("native-reference")
        local = report("attention-gap")
        self.assertEqual(
            local["reference_sha256"], digest(ROOT / "native-reference.json")
        )
        self.assertEqual(local["identity"], base["identity"])
        self.assertEqual(
            local["replay_prefixes"], sorted({r["prefix"] for r in base["branches"]})
        )
        correct = {"local": 0, "stock": 0}
        counts = {"source": [0, 0, 0], "teacher_forced": [0, 0, 0]}

        def check(group, x, y):
            same = x["token"] == y["token"]
            exact = x["logits_sha256"] == y["logits_sha256"]
            self.assertEqual((same, exact), (x["same_prediction"], x["same_logits"]))
            counts[group][0] += 1
            counts[group][1] += same
            counts[group][2] += exact

        for i, (x, y) in enumerate(
            zip(local["samples"], base["blocks"], strict=True), 1
        ):
            check("source", x, y)
            self.assertEqual(x["end"], i * BLOCK)
            self.assertEqual(x["next_id"] is None, x["end"] == CONTEXT)
            if x["next_id"] is not None:
                correct["local"] += x["token"] == x["next_id"]
                correct["stock"] += y["token"] == x["next_id"]
        for x, y in zip(
            local["teacher_forced_branches"], base["branches"], strict=True
        ):
            self.assertEqual((x["prefix"], x["question"]), (y["prefix"], y["question"]))
            for a, b in zip(x["scores"], y["scores"], strict=True):
                check("teacher_forced", a, b)
        summary = local["summary"]
        self.assertEqual(summary["next_tokens_labeled"], CONTEXT // BLOCK - 1)
        for key, n in correct.items():
            self.assertEqual(summary[key + "_correct"], n)
        for k, (total, same, exact) in counts.items():
            self.assertEqual(total, summary[k + "_positions"])
            self.assertEqual(same, summary[k + "_same_predictions"])
            self.assertEqual(exact, summary[k + "_same_logits"])
            self.assertLess(same, total)
