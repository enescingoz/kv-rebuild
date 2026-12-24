"""Recompute the semantic-rewind results from the saved digests and predictions."""

import json
import os
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from alias_replication import make_aliases
from cone import Tape
from native import DEFAULT_MODEL
from rewind_trial import summary

RUNS = Path(__file__).resolve().parents[1] / "runs" / "overnight"


def report(name):
    return json.loads((RUNS / f"semantic-{name}.json").read_bytes())


class RewindResults(unittest.TestCase):
    def test_signatures_and_oracle_are_separate(self):
        ref = report("reference")
        trial = report("trial")
        stream = report("stream")
        self.assertEqual(stream["identity"], ref["identity"])
        self.assertEqual(stream["identity"], trial["identity"])
        self.assertEqual(
            stream["reference_sha256"],
            sha256((RUNS / "semantic-reference.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(ref["processed"], 4194304)
        self.assertEqual(len(ref["rows"]), 64)
        self.assertEqual(summary(stream["rows"]), stream["summary"])
        self.assertEqual(summary(trial["rows"]), trial["summary"])
        exact = known = total = 0
        for goal, a, b in zip(ref["rows"], stream["rows"], trial["rows"], strict=True):
            self.assertEqual(a["found"], b["found"])
            if a["found"]:
                for method in ("resume", "read"):
                    self.assertEqual(a[method]["signature"], b[method]["signature"])
                    self.assertEqual(a[method]["reply"], b[method]["reply"])
            self.assertEqual(a["correct_span"], a["found"] == [goal["span"]])
            if a["correct_span"]:
                self.assertNotIn("oracle_signature", a)
                sig = a["resume"]["signature"]
                total += sig["logits_count"]
                exact += sig == goal["reference"]
            else:
                sig = a["oracle_signature"]
            known += sig == goal["reference"]
        self.assertEqual((exact, known, total), (61, 64, 148289536))

    def test_read_controls(self):
        controls = report("controls")
        total = {}
        for pool in ("alias_replication", "alias_challenge"):
            data = controls[pool]
            self.assertEqual(len(data["rows"]), 64)
            for key, stats in data["summary"].items():
                hits = sum(
                    r["correct_span"]
                    and r["methods"][key]["name"].casefold() == r["expected"].casefold()
                    for r in data["rows"]
                )
                self.assertEqual(hits, stats["supported"])
                total[key] = total.get(key, 0) + hits
        self.assertEqual(
            total,
            {
                "full": 121,
                "visible": 120,
                "compact": 112,
                "bare": 78,
                "framed": 109,
                "no_note": 0,
            },
        )

    @unittest.skipUnless(
        os.getenv("CHECK_MODEL") == "1", "Needs pinned tokenizer and Python corpus"
    )
    def test_verify_every_id_against_pre_archive_stream(self):
        tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
        original = Tape.build
        counts = []

        def checked(chunks):
            source = np.concatenate(list(chunks))
            tape = original([source])
            np.testing.assert_array_equal(tape.read(0, tape.size), source)
            counts.append(tape.size)
            return tape

        with patch.object(Tape, "build", side_effect=checked):
            tape, _ = make_aliases(tok)
        self.assertEqual(counts, [4194304])
        self.assertEqual(
            sha256(tape.data).hexdigest(), report("stream")["identity"]["tape_sha256"]
        )
