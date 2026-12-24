"""Verify conservative routing and paired replay without reading any private inputs."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from refusal_gate import answer, decide, paired, run

ROOT = Path(__file__).resolve().parents[1] / "runs" / "research"


class RefusalTests(unittest.TestCase):
    def test_policy_order(self):
        for state in ("answered", "invalid", "unknown"):
            self.assertEqual(decide(False, state, "short_first"), state)
            self.assertEqual(decide(True, state, "short_first"), "unknown")
            self.assertEqual(decide(True, state, "cited"), state)
        self.assertEqual(decide(True, "invalid", "cited_first"), "invalid")
        self.assertEqual(decide(True, "answered", "cited_first"), "unknown")
        for args in [
            (1, "answered", "cited"),
            (False, "empty", "short_first"),
            (True, "invalid", "both"),
        ]:
            with self.assertRaises(ValueError):
                decide(*args)

    def test_both_routes_use_one_reader(self):
        reader = object()
        with (
            patch("reader_trial.select", return_value=[]),
            patch("cited_reader.select", return_value=[]),
            patch("focused_qa.short_answer") as first,
            patch("bounded_citations.read") as second,
        ):
            first.return_value = ("Unknown.", 45)
            args = (reader, None, None, [], [], [], [], "Where?", "today")
            decision = answer(*args)
            self.assertEqual((decision["status"], decision["sources"]), ("unknown", []))
            second.assert_not_called()
            first.return_value = ("London", 42)
            second.return_value = {"status": "invalid", "sources": []}
            result = answer(*args)
            self.assertEqual(result["status"], "invalid")
            self.assertIs(first.call_args.args[0], reader)
            self.assertIs(second.call_args.args[0], reader)

    def test_preserved_trials(self):
        paths = SimpleNamespace(
            baseline=ROOT / "reader-4b.json",
            trial=ROOT / "retry-4b.json",
            audit=ROOT / "retry-4b-audit.json",
        )
        report = run(paths)
        self.assertEqual(report, json.loads((ROOT / "refusal-gate.json").read_bytes()))
        for key, miss, wrong, refuse in (
            ("cited", 5, 18, 28),
            ("cited_first", 9, 14, 43),
            ("short_first", 15, 14, 46),
        ):
            item = report["methods"][key]
            self.assertEqual((item["exact"], item["exact_cited"]), (148, 90))
            self.assertEqual(
                (item["correct_refusal"], item["guesses"], item["false_refusal"]),
                (miss, wrong, refuse),
            )
            self.assertEqual(item["invalid_missing"] + miss + wrong, 30)
            self.assertEqual(item["answered"] + refuse + item["invalid_positive"], 470)
        inputs = [
            json.loads(p.read_bytes())
            for p in (paths.baseline, paths.trial, paths.audit)
        ]
        inputs[1]["queries"].reverse()
        with self.assertRaises(ValueError):
            list(paired(*inputs))
        inputs[1]["queries"].reverse()
        inputs[0]["sha256"]["reader"] = {}
        with self.assertRaises(ValueError):
            list(paired(*inputs))
