"""Check recorded results and, with CHECK_MODEL=1, the original benchmark inputs."""

import json
import os
import random
import re
import unittest
from hashlib import sha256
from pathlib import Path
from statistics import median

from check_seek import N
from cone import DIGITS, ENTRY, GROUP, HEADER, PAGE
from native import BYTES_PER_POSITION, LAYERS, SINK
from pages import CAP, STEP, TAIL
from recall import SEEDS, cases, records

RUNS = Path(__file__).resolve().parents[2] / "runs"


def read(name):
    return json.loads((RUNS / (name + ".json")).read_text())


class Evidence(unittest.TestCase):
    def test_all_cases_and_scores(self):
        data = read("kv_only/pages")
        for suite, rows in data.items():
            configs = list(cases(suite))
            self.assertEqual(len(configs), len(rows))
            for cfg, row in zip(configs, rows, strict=True):
                self.assertEqual(
                    tuple(row[k] for k in ("case", "tokens", "seed", "questions")), cfg
                )
                source, targets = records(*cfg)
                self.assertEqual(row["insertions"], len(source))
                self.assertLessEqual(
                    max(row["write_peak_bytes"], row["read_peak_bytes"]), CAP
                )
                for style, totals in row["scores"].items():
                    actual = [p for p in row["predictions"] if p["style"] == style]
                    self.assertEqual(len(targets), len(actual))
                    for p, t in zip(actual, targets, strict=True):
                        self.assertEqual(
                            (p["label"], p["offset"], p["expected"]),
                            (t.label, t.position, t.value),
                        )
                        self.assertFalse(p["selected"] and not p["stored"])
                        s = p["decoded"]
                        if cfg[0] in ("shipment", "colors"):
                            m = re.match(
                                r"[0-9]+" if cfg[0] == "shipment" else r" [A-Za-z]+", s
                            )
                            s = m[0] if m else ""
                        self.assertEqual(p["correct"], s == t.value)
                    self.assertEqual(
                        totals,
                        {
                            k: sum(p[k] for p in actual)
                            for k in ("stored", "selected", "correct")
                        },
                    )

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires the Qwen tokenizer")
    def test_python_control_inputs(self):
        """The six source files are also the fixed text for the 8K controls."""
        import numpy as np
        from tokenizers import Tokenizer

        from controls import code_blocks
        from experiment import probes
        from native import DEFAULT_MODEL

        tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
        cases = read("kv_only/controls")["code"] + read("kv_only/matched")["compare"]
        for n, seed, count, digest in sorted(
            {(r["tokens"], r["seed"], r["probes"], r["input_sha256"]) for r in cases}
        ):
            with self.subTest(tokens=n, seed=seed, probes=count):
                original = code_blocks(tok, n, seed, probes(n, seed, count))
                ids = np.asarray(list(original), dtype="<u4")
                self.assertEqual(ids.size, n)
                self.assertEqual(sha256(ids.tobytes()).hexdigest(), digest)

    def test_matched_inputs(self):
        pages = read("kv_only/pages")
        controls = read("kv_only/controls")
        for row in pages["reference"]:
            name = (
                "code"
                if row["case"] == "python"
                else "8k"
                if row["tokens"] == 8192
                else "64k"
            )
            references = [r for r in controls[name] if r["probes"] == row["questions"]]
            self.assertTrue(references)
            for ref in references:
                self.assertEqual(row["input_sha256"], ref["input_sha256"])
        full = read("kv_only/matched")["compare"]
        self.assertEqual(len(full), 8)
        for seed in (10719, *SEEDS):
            page = next(
                p
                for p in pages["reference"] + pages["seeds"]
                if p["seed"] == seed and p["case"] == "python" and p["questions"] == 16
            )
            pair = [c for c in full if c["seed"] == seed]
            self.assertEqual({c["policy"] for c in pair}, {"full", "rare"})
            for baseline in pair:
                self.assertEqual(page["input_sha256"], baseline["input_sha256"])
                self.assertEqual(
                    baseline["correct"],
                    sum(r["expected"] == r["actual"] for r in baseline["answers"]),
                )
                for a, b in zip(
                    baseline["answers"], page["predictions"][:16], strict=True
                ):
                    self.assertTrue(
                        all(a[k] == b[k] for k in ("expected", "label", "offset"))
                    )

    def test_seek_checks(self):
        audit = read("seek")
        overhead = HEADER.size + (ENTRY.size + 1) * (N // PAGE)
        for row in audit["storage"]:
            self.assertEqual(row["ids_checked"], N)
            self.assertLessEqual(row["tape_bytes"], overhead + N // GROUP * DIGITS)
            self.assertEqual(
                row["tape_plus_logical_kv_bytes"],
                row["tape_bytes"] + (SINK + TAIL + STEP) * BYTES_PER_POSITION,
            )
        self.assertTrue(audit["checks"])
        for row in audit["checks"]:
            self.assertEqual(row["kv_bit_mismatches"] + row["hidden_bit_mismatches"], 0)
            self.assertGreater(row["short_kv_elements_different"], 0)
            if row["reference"] == "sequential":
                self.assertLess(row["block"] * STEP, audit["sequential_tokens"])

    @unittest.skipUnless(
        os.getenv("CHECK_MODEL") == "1", "Requires the BF16 checkpoint"
    )
    def test_memory_accounting(self):
        """Validate the projected and local totals without loading any weights."""
        from native import DEFAULT_MODEL

        with (DEFAULT_MODEL / "model.safetensors").open("rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        header.pop("__metadata__", None)
        self.assertEqual({t["dtype"] for t in header.values()}, {"BF16"})
        weights = sum(b - a for a, b in (t["data_offsets"] for t in header.values()))
        self.assertEqual(weights, 3_087_428_608)
        audit = read("continuous")
        local = next(r for r in audit["storage"] if r["source"] == "python")
        self.assertEqual(weights + local["tape_plus_logical_kv_bytes"], 3_092_996_876)
        dense = BYTES_PER_POSITION * audit["sequential_tokens"]
        self.assertEqual(dense, 112 * 1024**3)
        self.assertEqual(weights + dense, 123_346_512_896)

    def test_continuous_evidence(self):
        data = read("continuous")
        self.assertEqual(data["sequential_tokens"], N)
        self.assertEqual(data["seek_input"], "python")
        self.assertEqual(data["storage"], read("seek")["storage"])
        self.assertEqual(data["resumed_at"], [])
        total = N // STEP
        stride = PAGE // STEP
        # Recreate the sampling plan independently of the recorded answers.
        rng = random.Random(data["seed"])
        required = {
            LAYERS + 1,
            stride - 1,
            stride,
            total // 4,
            total // 2,
            3 * total // 4,
            total - 1,
        }
        for page in range(N // PAGE):
            first = max(page * stride, LAYERS + 1)
            required.add(rng.randrange(first, (page + 1) * stride))
        checks = data["checks"]
        self.assertEqual([r["block"] for r in checks], sorted(required))
        for row in checks:
            self.assertEqual(row["reference"], "sequential")
            self.assertEqual(
                row["kv_elements"], (STEP + SINK + TAIL) * BYTES_PER_POSITION // 2
            )
            self.assertEqual(row["hidden_elements"], STEP * 1536)
            for key in ("kv", "hidden"):
                self.assertEqual(row[f"{key}_bit_mismatches"], 0)
                self.assertGreater(row[f"short_{key}_elements_different"], 0)
                self.assertLessEqual(
                    row[f"short_{key}_elements_different"], row[f"{key}_elements"]
                )

    def test_two_histories(self):
        d = read("distinguish")
        self.assertTrue(all(d["originally_retained"]))
        self.assertTrue(d["identical_sealed_tensors"])
        a, b = d["results"]
        self.assertNotEqual(a["expected"], b["expected"])
        self.assertEqual(a["sealed_reply"], b["sealed_reply"])
        for p in (a, b):
            self.assertEqual(p["expected"], p["reconstructed_reply"])

    def test_posthoc_sample(self):
        d = read("readback")
        rng = random.Random(int(d["checksum"], 16))
        expected = sorted(rng.sample(range(d["insertions"]), d["asked"]))
        self.assertEqual([r["offset"] // 1024 for r in d["predictions"]], expected)
        self.assertEqual(len({r["key"] for r in d["predictions"]}), d["asked"])
        for row in d["predictions"]:
            s = row["decoded"]
            if row["kind"] == "color":
                s = s.strip().split(".", 1)[0].split("\n", 1)[0]
            self.assertEqual(s == row["expected"], row["correct"])
        self.assertEqual(d["correct"], sum(r["correct"] for r in d["predictions"]))


class Comparisons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = read("continuous")
        cls.archive = next(s for s in cls.audit["storage"] if s["source"] == "python")

    def test_stock_and_local_predictions(self):
        dense = read("comparisons/dense")
        self.assertEqual(dense["archive"], self.archive)
        self.assertEqual(dense["dense_logical_kv_bytes"], 8192 * BYTES_PER_POSITION)
        self.assertEqual(dense["block_size"], STEP)
        rows = dense["rows"]
        self.assertEqual(len(rows) * STEP, dense["tokens"])
        for i, row in enumerate(rows):
            self.assertEqual((row["block"], row["end"]), (i, (i + 1) * STEP))
        self.assertEqual(
            [r["seek_vs_local_unequal"] for r in rows if "seek_vs_local_unequal" in r],
            [0] * 5,
        )
        totals = dense["totals"]
        for key, total in totals.items():
            self.assertEqual(total, sum(r[key] for r in rows))
        self.assertEqual(
            (
                dense["tokens"],
                totals["dense_next_correct"],
                totals["local_next_correct"],
                totals["next_token_disagreements"],
            ),
            (8192, 7163, 6398, 1333),
        )

    def test_replay_subset_and_medians(self):
        paired = read("comparisons/replay")
        self.assertEqual(paired["storage"], self.archive)
        rows = paired["samples"]
        blocks = [r["block"] for r in self.audit["checks"]]
        indices = [i * (len(blocks) - 1) // 11 for i in range(12)]
        self.assertEqual([r["block"] for r in rows], [blocks[i] for i in indices])
        for row in rows:
            self.assertEqual(row["kv_elements_unequal"], 0)
            self.assertEqual(row["hidden_elements_unequal"], 0)
        for method in ("partial_layers", "all_layers"):
            self.assertEqual(paired["medians"][method], median(r[method] for r in rows))

    def test_paired_readers(self):
        original = read("readback")
        paired = read("comparisons/lookups")
        self.assertEqual(paired["checksum"], original["checksum"])
        self.assertEqual(len(paired["samples"]), 32)
        for method in ("rebuild", "fresh"):
            rows = [pair[method] for pair in paired["samples"]]
            for row, ref in zip(rows, original["predictions"], strict=True):
                for field in ("key", "kind", "expected", "offset"):
                    self.assertEqual(row[field], ref[field])
                answer = row["decoded"]
                if row["kind"] == "color":
                    answer = answer.strip().split(".", 1)[0].split("\n", 1)[0]
                self.assertEqual(row["correct"], answer == ref["expected"])
            self.assertEqual(paired[method]["correct"], sum(r["correct"] for r in rows))
            for key in ("total_seconds", "search_seconds", "seek_seconds"):
                self.assertEqual(paired[method][key], median(r[key] for r in rows))
