"""Compact reader unit tests and saved benchmark audits."""

import json
import os
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from compact_reader import EVIDENCE, LIMIT, RECENT, Bindings, Reader, tokenizer
from compact_trial import LENGTHS, checks, corpus
from cone import Tape
from experiment import encode

ROOT = Path(__file__).resolve().parents[1] / "runs/compact"


class CompactTests(unittest.TestCase):
    def test_unique_assignments(self):
        symbols = Bindings(
            'ALIAS = HOME_COLOR\nHOME_COLOR = "green"\nSHARED = "a"\nSHARED = "b"\nLOOP = OTHER\nOTHER = LOOP\n'
        )
        self.assertEqual(
            symbols.lookup("Which ALIAS?"),
            ['HOME_COLOR = "green"', "ALIAS = HOME_COLOR"],
        )
        for q in ("SHARED", "LOOP", "MISSING", "ALIAS_EXTRA"):
            self.assertEqual(symbols.lookup(q), [])

    def test_context_guard(self):
        reader = Reader.__new__(Reader)
        reader.ids = [1] * 5000
        for q, steps in [([], 1), ([1], 0), ([1], LIMIT - RECENT - EVIDENCE + 1)]:
            with self.assertRaises(ValueError):
                reader.query(q, steps)

    @unittest.skipUnless(os.getenv("CHECK_COMPACT") == "1", "Needs local 4-bit weights")
    def test_old_symbol(self):
        tok = tokenizer()
        ids = encode(
            tok,
            'EDGE_COLOR = "pink"\n'
            + "\n# unrelated text" * 500
            + "\nTHE_COLOR = EDGE_COLOR\n",
        )
        reader = Reader(Tape.build([ids]))
        q = encode(tok, "Value of THE_COLOR?")
        self.assertIn("pink", tok.decode(reader.evidence(q)))
        out, stats = reader.query(q, 4)
        self.assertLessEqual(stats["positions"], LIMIT)
        self.assertTrue(out)
        self.assertEqual(reader.ids.tolist(), ids)

    @unittest.skipUnless(os.getenv("CHECK_COMPACT") == "1", "Needs local 4-bit weights")
    def test_reopen_two_million_ids(self):
        import numpy as np

        report = json.loads((ROOT / "compact-2097152.json").read_bytes())
        ids, cases = corpus(tokenizer(), report["n"])
        self.assertEqual(sha256(ids.tobytes()).hexdigest(), report["input_sha256"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.qbc"
            path.write_bytes(Tape.build([ids]).data)
            self.assertEqual(path.stat().st_size, report["archive_bytes"])
            reader = Reader(Tape(path.read_bytes()))
            np.testing.assert_array_equal(reader.ids, ids)
            for _, question, expected in (cases[0], cases[-1]):
                tokens, _ = reader.query(question, 1)
                self.assertEqual(tokens, [expected])

    def test_archive_ladder(self):
        weights = set()
        for n in LENGTHS:
            r = json.loads((ROOT / f"compact-{n}.json").read_bytes())
            self.assertEqual(r["n"], n)
            weights.add(r["weights_sha256"])
            self.assertTrue(all(checks(r).values()))
            self.assertFalse(checks({**r, "ids_verified": 0})["archive"])
            wrong = [dict(a) for a in r["answers"]]
            wrong[0]["token"] = -1
            self.assertFalse(checks({**r, "answers": wrong})["lookup"])
            for sample in r["decode"]:
                self.assertEqual(sample["positions"], sample["prompt"] + 255)
                self.assertLessEqual(sample["positions"], LIMIT)
                self.assertEqual(
                    sample["allocated"],
                    ((sample["positions"] + 255) // 256) * 256 * 28672,
                )
                self.assertAlmostEqual(
                    sample["tps"], 255 / (sample["total"] - sample["first"])
                )
                self.assertEqual(
                    sample["eos"],
                    sample["ids"].index(151643) + 1
                    if 151643 in sample["ids"]
                    else None,
                )
            if n <= 130560:
                reference = json.loads(
                    (ROOT.parent / "reader" / f"stock-{n}.json").read_bytes()
                )
                full = json.loads((ROOT / f"stock-{n}.json").read_bytes())
                self.assertEqual(reference["input_sha256"], r["input_sha256"])
                self.assertEqual(full["n"], n)
                self.assertEqual(len(full["ids"]), 256)
                self.assertEqual(len(full["answers"]), len(r["answers"]))
                self.assertEqual(
                    [a["target"] for a in r["answers"]],
                    [a["expected"] for a in reference["answers"][: len(r["answers"])]],
                )
                self.assertEqual(
                    sum(
                        t == a["target"]
                        for t, a in zip(full["answers"], r["answers"], strict=True)
                    ),
                    18 if n == 65536 else 8,
                )
        self.assertEqual(len(weights), 1)

    def test_symbols(self):
        for n in LENGTHS:
            rows = json.loads((ROOT / f"symbols-{n}.json").read_bytes())
            self.assertEqual(len(rows), 18)
            self.assertTrue(all(r["lines_match"] for r in rows))
            self.assertEqual(len({r["key"] for r in rows}), 18)
            for kind in ("direct", "alias", "absent"):
                self.assertEqual(sum(r["kind"] == kind for r in rows), 6)
