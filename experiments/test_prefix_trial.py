"""Tie all short grouped probes to the pre-existing, independent outputs."""

import json
import unittest
from copy import deepcopy
from hashlib import sha256

from decode_reference import RUNS
from dense_reference import digest
from packed_archive import FORMAT
from prefix_trial import SOURCES, prefix_segments, reference, verify


class PrefixTrialTests(unittest.TestCase):
    def test_reject_mutations_and_partial_segments(self):
        info = {"tokens": 64}
        first = {"start": 0, "rows": 64, "tag": 2}
        full = {
            "format": FORMAT,
            "identity": {"tokens": 128},
            "segments": [first, {"start": 64, "rows": 64}],
        }
        old = {"format": FORMAT, "identity": info, "segments": [first]}
        build = {
            "identity": info,
            "tokens_verified": 64,
            "manifest_sha256": sha256(json.dumps(old, indent=2).encode()).hexdigest(),
        }
        self.assertEqual(prefix_segments(full, build, info), [first])
        for change in ({"tag": 1}, {"rows": 65}, {"rows": 63}):
            fake = deepcopy(full)
            fake["segments"][0].update(change)
            with self.assertRaises(ValueError):
                prefix_segments(fake, build, info)

    def test_every_probe_matches_the_corresponding_control(self):
        for n in SOURCES:
            with self.subTest(tokens=n):
                row = json.loads((RUNS / f"dynamic/probes-{n}.json").read_bytes())
                path = reference(n)
                self.assertEqual(row["reference_sha256"], digest(path))
                ctrl = json.loads(path.read_bytes())
                verify(row, ctrl)
                buildpath = RUNS / f"research/seg-{n}.json"
                self.assertEqual(row["build_sha256"], digest(buildpath))
                build = json.loads(buildpath.read_bytes())
                for name in ("identity", "manifest_sha256", "packed_bytes"):
                    self.assertEqual(row[name], build[name])
                self.assertEqual(row["method"], "grouped_metal")
                self.assertEqual(
                    (row["depth"], row["width"], row["rows"]), (2, 7, 12288)
                )
                self.assertLess(row["peak_bytes"], 7_000_000_000)
                self.assertGreater(row["peak_bytes"], 0)
                for probe in row["probes"]:
                    scans = len(probe["rounds"])
                    self.assertEqual(
                        probe["kv_bytes_read"], scans * row["packed_bytes"]
                    )
                    self.assertEqual(probe["decoded_bytes"], scans * n * 28672)
                    self.assertAlmostEqual(
                        probe["decode_tps"], 3 / (probe["total_s"] - probe["first_s"])
                    )
                    self.assertEqual(probe["first_s"], probe["rounds"][0]["emitted_s"])
                    self.assertEqual(sum(r["released"] for r in probe["rounds"]), 4)
                    count = 0
                    for r in probe["rounds"]:
                        edges = {
                            (parent, token): i
                            for i, (parent, token) in enumerate(r["nodes"], 1)
                        }
                        j = 0
                        pos = count
                        while True:
                            token = probe["scores"][count]["token"]
                            count += 1
                            if (j, token) not in edges:
                                break
                            j = edges[j, token]
                        self.assertEqual(
                            (r["selected"], r["released"]), (j, count - pos)
                        )
                    self.assertEqual(count, 4)
                for key in ("token", "hidden_sha256", "logits_sha256"):
                    fake = deepcopy(row)
                    fake["probes"][2]["scores"][3][key] = None
                    with self.assertRaises(ValueError):
                        verify(fake, ctrl)
