"""Recompute scores and cross-check dev reports against the public references."""

import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

import readback
from ask_history import matches, summarize

ROOT = Path(__file__).resolve().parents[1] / "runs"


def report(name):
    return json.loads((ROOT / "dev" / f"{name}.json").read_text())


class Findings(unittest.TestCase):
    def test_previously_audited_input_and_independent_control(self):
        data = report("direct")
        previous = json.loads((ROOT / "continuous.json").read_text())
        python = next(row for row in previous["storage"] if row["source"] == "python")
        for field in ("ids_checked", "input_sha256", "tape_bytes"):
            self.assertEqual(data[field], python[field])
        self.assertEqual(
            data["logical_kv_bytes"] + data["tape_bytes"],
            python["tape_plus_logical_kv_bytes"],
        )
        self.assertEqual(data["checks"][-1]["tokens"], data["tokens"])
        self.assertEqual(data["checks"][-1]["reference_first_id"], data["first"]["id"])
        self.assertTrue(data["passed"])
        self.assertEqual(
            [r["reference"] for r in data["checks"]],
            ["sequential"] * 3 + ["opening_plus_suffix"] * 3,
        )
        for r in data["checks"]:
            self.assertEqual(r["logits_checked"], r["greedy_checked"] * 151936)
            self.assertGreater(r["control_logits_unequal"], 0)
            for k in ["greedy", "logits", "kv", "hidden"]:
                self.assertEqual(r[k + "_unequal"], 0)
        elapsed = [row["seconds"] for row in data["warm_seeks"]]
        self.assertAlmostEqual(data["median_seek_s"], np.median(elapsed))
        self.assertAlmostEqual(data["p95_seek_s"], np.percentile(elapsed, 95))

    def test_answer_fields_and_match_to_cpu_only_run(self):
        base = report("indexed")
        data = report("answers")
        for key in (
            "sample",
            "tape_sha256",
            "token_sha256",
            "index_sha256",
            "index_bytes",
            "tape_bytes",
        ):
            self.assertEqual(base[key], data[key])
        self.assertEqual(base["retrieval"]["failures"], [])
        self.assertEqual(data["retrieval"]["failures"], [])
        self.assertEqual(data["sample"]["published_overlap"], [])
        for result in data["answers"].values():
            rows = result["predictions"]
            self.assertEqual(len({r["key"] for r in rows}), result["asked"])
            for row in rows:
                actual = row.copy()
                readback.grade(actual, row["expected"])
                self.assertEqual(row["correct"], actual["correct"])
            self.assertEqual(result["correct"], sum(row["correct"] for row in rows))
            self.assertAlmostEqual(
                result["p50_ms"],
                1000 * np.median([r["total_seconds"] for r in rows]),
                places=3,
            )
        reread = data["answers"]["reread"]["predictions"]
        self.assertEqual(Counter(r["kind"] for r in reread), data["sample"]["fields"])
        for i, row in enumerate(data["answers"]["rebuild"]["predictions"]):
            for key in ("key", "offset", "expected", "kind"):
                self.assertEqual(row[key], reread[i][key])

    def test_paired_passage_search(self):
        first, second = report("marked"), report("comments")
        self.assertEqual(first["code_sha256"], second["code_sha256"])
        self.assertEqual(
            first["weights_and_tokenizer_sha256"],
            second["weights_and_tokenizer_sha256"],
        )
        self.assertGreater(second["candidates"], first["candidates"])
        self.assertNotEqual(first["tape_sha256"], second["tape_sha256"])
        for a, b in zip(first["questions"], second["questions"], strict=True):
            for field in ("kind", "question", "expected", "evidence"):
                self.assertEqual(a[field], b[field])
        for data in (first, second):
            rows = data["questions"]
            self.assertEqual(
                data["tape_bytes"] + data["index_bytes"], data["tape_plus_index_bytes"]
            )
            self.assertEqual(data["summary"], summarize(rows))
            self.assertEqual(len({r["question"] for r in rows}), 48)
            for row in rows:
                needed = set(map(tuple, row["evidence"]))
                for key, spans in row["ranks"].items():
                    hits = set(map(tuple, spans))
                    self.assertEqual(needed <= hits, row["retrieved"][key])
                    if key == "focused":
                        self.assertTrue(hits <= set(map(tuple, row["ranks"]["linked"])))
                    else:
                        self.assertEqual(len(hits), data["k"])
                for answer in row["answers"].values():
                    self.assertEqual(
                        matches(answer["decoded"], row["expected"]), answer["correct"]
                    )
