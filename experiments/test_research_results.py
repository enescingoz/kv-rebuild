"""Check the new disk experiments against the original stock run without MLX."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "runs"
REF = ROOT / "overnight/native-reference.json"
DATA = ROOT / "research"


class ReaderControl(unittest.TestCase):
    def test_same_questions_and_evidence(self):
        prior = json.loads((ROOT / "overnight/focused-qa.json").read_bytes())
        current = json.loads((DATA / "reader-4b.json").read_bytes())
        for key in ("dataset", "rankings"):
            self.assertEqual(prior["sha256"][key], current["sha256"][key])
        self.assertEqual(prior["sha256"]["script"], current["sha256"]["prompt_script"])
        gained = lost = declined = correct = positive = 0
        for i, (x, y) in enumerate(
            zip(prior["queries"], current["queries"], strict=True)
        ):
            self.assertEqual(i, y["row"])
            self.assertEqual(
                (x["type"], x["unanswerable"]), (y["type"], y["unanswerable"])
            )
            if y["unanswerable"]:
                correct += y["abstained"]
            else:
                self.assertEqual(x["reference_in_evidence"], y["reference_in_evidence"])
                gained += y["exact"] and not x["exact"]
                lost += x["exact"] and not y["exact"]
                declined += y["abstained"]
                positive += y["exact"]
        self.assertEqual(len(current["queries"]), 500)
        self.assertEqual(
            (positive, gained, lost, correct, declined), (141, 57, 26, 14, 35)
        )


class DenseControls(unittest.TestCase):
    def setUp(self):
        self.stock = json.loads(REF.read_bytes())

    def read(self, name):
        path = DATA / f"{name}.json"
        run = json.loads(path.read_bytes())
        self.assertEqual(run["reference_sha256"], sha256(REF.read_bytes()).hexdigest())
        self.assertEqual(run["identity"], self.stock["identity"])
        peaks = [
            int(line.split()[0])
            for line in path.with_suffix(".time").read_text().splitlines()
            if line.endswith("peak memory footprint")
        ]
        self.assertEqual(len(peaks), 1)
        self.assertTrue(0 < peaks[0] < 5_000_000_000)
        return run

    def test_all_28_layers(self):
        r = self.read("packed-control")
        self.assertEqual(r["layer_sha256"], self.stock["layer_sha256"])
        self.assertEqual(len(r["layer_sha256"]), 28)
        self.assertEqual(r["decoded_bytes"], self.stock["identity"]["kv_bytes"])
        self.assertEqual(r["payload_bytes"] + r["manifest_bytes"], 2820365612)

    def test_packed_branches(self):
        for name in ("packed-staged", "packed-parallel"):
            r = self.read(name)
            self.assertEqual(r.get("parallel", False), name == "packed-parallel")
            self.assertTrue(r["passed"] and r["direct"])
            self.assertFalse(r["resident"])
            self.assertEqual(r["packed_bytes_read"], 11_281_412_848)
            self.assertEqual(r["read_bytes"], 14_973_665_280)
            self.assertEqual(r["packed_bytes"], 2_820_353_212)
            for b, s in zip(r["branches"], self.stock["branches"], strict=True):
                for k in ("prefix", "question", "scores"):
                    self.assertEqual(b[k], s[k])

    def test_single_request_table(self):
        doc = (ROOT.parent / "docs/packed_attention.md").read_text(encoding="utf-8")
        cases = [self.read(f"{kind}-single")["branches"] for kind in ("copy", "direct")]
        for prefix in sorted({b["prefix"] for b in self.stock["branches"]}):
            cells = [f"{prefix:,}"]
            for key in ("first_s", "seconds"):
                for sample in cases:
                    seconds = median(b[key] for b in sample if b["prefix"] == prefix)
                    cells.append(f"{seconds:.3f} s")
            self.assertIn("| " + " | ".join(cells) + " |", doc.replace("**", ""))

    def test_prediction_hidden_and_logit_fingerprints(self):
        for name in (
            "copy-resident",
            "direct-batch",
            "copy-staged",
            "direct-staged",
            "copy-single",
            "direct-single",
        ):
            with self.subTest(name=name):
                r = self.read(name)
                self.assertEqual(r["direct"], name.startswith("direct"))
                self.assertEqual(r["resident"], not name.endswith("staged"))
                serial = name.endswith("single")
                self.assertEqual(r.get("serial", False), serial)
                self.assertTrue(r["passed"])
                prefixes = []
                for b, s in zip(r["branches"], self.stock["branches"], strict=True):
                    for k in ("prefix", "question", "scores"):
                        self.assertEqual(b[k], s[k])
                    prefixes.append(b["prefix"])
                self.assertEqual(len(prefixes), 15)
                n = sum(prefixes) if serial else max(prefixes)
                self.assertEqual(r["read_bytes"], n * 28672 * 4)


if __name__ == "__main__":
    unittest.main()
