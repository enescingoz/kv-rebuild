"""Frozen cases and checks that separate reference parity from recall."""

import json
import unittest
from pathlib import Path

from .certificate import fingerprint
from .probes import normalized, prompts, score, verify_prompts

ROOT = Path(__file__).resolve().parents[2] / "runs/qwen4"

SUITES = {
    131072: "11617aceca9396eefbf123a9de7f53c7c24ff2f4983a9a3d7de5cdfa39cb065a",
    524288: "0a2bb9f014b45237728fbf9b181b2ca7e7068b252d790e3e5d68454168dfe834",
    1000000: "b1145b99d21ee71b2479aa02e0deb1d738405b448bfbeeed8a21a5c072b0abb3",
}


def cases(n):
    return json.loads((ROOT / "probes" / f"{n}.json").read_bytes())


class QuestionTest(unittest.TestCase):
    def test_frozen(self):
        for n, digest in SUITES.items():
            suite = cases(n)
            self.assertEqual(fingerprint(suite), digest)
            self.assertEqual(n, suite["count"])
            task = prompts(suite)
            self.assertEqual(len(verify_prompts(task, n, suite["sha256"])), 14)
            self.assertEqual(set(task), {"prefix", "prefix_sha256", "questions"})
            self.assertNotIn("expected", json.dumps(task))
            self.assertNotIn("tokens", json.dumps(task))
            offsets = [
                c["tokens"][0] for c in suite["cases"] if c["kind"] == "ordinary"
            ]
            self.assertEqual(sorted(set(offsets)), offsets)
            self.assertEqual(len(offsets), 10)
            self.assertLess(offsets[0], n // 100)
            self.assertGreater(offsets[-1], n * 0.98)
            self.assertLess(offsets[-1], n)

    def test_no_gold_or_mixed_prefix(self):
        suite = cases(131072)
        task = prompts(suite)
        for bad in [
            suite,
            {**task, "prefix": 524288},
            {**task, "prefix_sha256": "0" * 64},
            {**task, "questions": []},
            {**task, "questions": ["X", "X"]},
            {**task, "expected": "Oxford"},
        ]:
            with self.assertRaises(ValueError):
                verify_prompts(bad, 131072, suite["sha256"])

    def test_equivalence_is_not_recall(self):
        original = ROOT / "131072"
        query, reference = (
            json.loads((original / f"{k}.json").read_bytes())
            for k in ("query", "reference")
        )
        examples = [
            {"kind": "example", "prompt": row["prompt"], "expected": row["expected"]}
            for row in query["results"]
        ]
        suite = {"count": 131072, "sha256": query["prefix_sha256"], "cases": examples}
        before = score(suite, query, reference)
        self.assertEqual(before["scores"], {"example": [5, 5]})
        examples[0]["expected"] = "Unknown"
        after = score(suite, query, reference)
        self.assertEqual(after["scores"], {"example": [4, 5]})
        self.assertEqual(before["parity"], after["parity"])
        examples.pop()
        with self.assertRaisesRegex(ValueError, "Missing question"):
            score(suite, query, reference)

    def test_numbered_services(self):
        n = 524288
        folder = ROOT / str(n) / "cases"
        suite = cases(n)
        query, ref, proof, result = [
            json.loads((folder / (name + ".json")).read_bytes())
            for name in ("query", "reference", "audit", "scores")
        ]
        self.assertEqual(score(suite, query, ref), result)
        self.assertEqual(proof["continuation"], result["parity"])
        self.assertEqual(
            proof["archive"],
            json.loads((folder.parent / "audit.json").read_bytes())["archive"],
        )
        self.assertEqual(result["parity"]["predictions"], 63)
        self.assertEqual(
            result["scores"],
            {"ordinary": [7, 10], "absent": [2, 2], "cross": [1, 1], "reverse": [1, 1]},
        )
        self.assertEqual(sum(result["correct"]), 11)

    def test_normalize(self):
        self.assertEqual(normalized("**Oxford**\n"), "oxford")
        self.assertEqual(normalized("Bristol,   Dover"), "bristol, dover")
        self.assertNotEqual(normalized("Possibly London"), "london")
        self.assertNotEqual(normalized("unknown, maybe Leeds"), "unknown")
