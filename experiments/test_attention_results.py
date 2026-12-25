"""Cross-check published dense extension tables without model weights or MLX."""

import json
import tempfile
import unittest
from pathlib import Path
from statistics import median

import attention_evidence as evidence
from test_benchmark_tables import cells, gb

REPORTS = evidence.RUNS / "research"
NATIVE = evidence.RUNS / "overnight/native-reference.json"
ROOT = evidence.RUNS / "overnight/million-build.json"
BUILT = 1310720
VERIFIED = 1310720


def measured(name, source):
    doc, key = evidence.snapshot(REPORTS / (name + ".json"))
    records, final = evidence.attempts(REPORTS, name, key, source)
    return doc, key, records, final


class DenseResults(unittest.TestCase):
    def test_readme_first_extension(self):
        report = evidence.verify(REPORTS, 1310720)
        row = report["boundaries"][-1]
        weights = 3_087_428_608  # BF16 tensor bytes checked in test_results.
        layers = row["matched_kv_digests"] // 2
        hidden = row["matched_raw_hidden_rows"]
        self.assertEqual(row["packed_bytes"], row["packed_bytes_per_prediction"])
        self.assertEqual(row["raw_kv_bytes"], row["tokens"] * 28 * 2 * 128 * 2 * 2)
        self.assertEqual(
            cells("README.md", f"Inference RAM at {row['tokens']:,} tokens"),
            [
                gb(weights + row["raw_kv_bytes"]),
                gb(row["query_process_peak_bytes"]) + " peak",
            ],
        )
        self.assertEqual(
            cells("README.md", "Packed KV on disk"), ["—", gb(row["packed_bytes"])]
        )
        expected = {
            "Median time after setup, first prediction / four predictions": (
                f"{row['median_first_s']:.2f} s / {row['median_branch_s']:.2f} s"
            ),
            "Layers with matching KV digests": f"{layers}/28",
            "New final hidden rows matched": f"{hidden:,}/{evidence.STEP:,}",
            "Greedy predictions matched across three prompts": (
                f"{row['matched_predictions']}/12"
            ),
            "BF16 logits / hidden values matched by digest": (
                f"{row['matched_logits']:,} / {row['matched_hidden']:,}"
            ),
        }
        for label, result in expected.items():
            with self.subTest(label=label):
                self.assertEqual(cells("README.md", label), [result])

    def test_published_reference_chain(self):
        verified = evidence.verify(REPORTS, VERIFIED)
        self.assertEqual(
            verified["independent_rows_after_anchor"], VERIFIED - evidence.BASE
        )
        self.assertEqual(verified["archive_ids_verified"], evidence.FULL)
        self.assertEqual(verified["archive_bytes_on_disk"], 2930444)
        self.assertTrue(verified["reader_passed"])
        self.assertEqual(verified["full_4m_reader_passed"], VERIFIED == evidence.FULL)
        self.assertTrue(verified["timing_files_complete"])
        self.assertEqual(verified["build_measurement_conflicts"], [1310720])
        for row in verified["boundaries"]:
            n = row["tokens"]
            report = evidence.read(REPORTS / f"attention-{n}.json")
            self.assertEqual(evidence.verify(REPORTS, n), report)
            self.assertEqual(report["boundaries"][-1], row)
            self.assertEqual(row["matched_raw_hidden_rows"], evidence.STEP)
            self.assertEqual(row["matched_kv_digests"], 56)
            self.assertEqual(row["matched_predictions"], 12)
            self.assertEqual(row["matched_hidden"], 66048)
            self.assertEqual(row["matched_logits"], 1823232)
            self.assertEqual(row["matched_normalized_boundary_values"], 1572864)
            self.assertEqual(row["matched_boundary_logits"], 303872)
            ref = report["timings"]["validation"][f"audit-{n}.time"]
            self.assertEqual(
                cells("docs/full_reference.md", f"After {n:,}"),
                [
                    "56/56",
                    "262,144/262,144",
                    "12/12",
                    "66,048",
                    "1,823,232",
                    gb(ref["peak_bytes"]),
                ],
            )

    def test_first_extension_has_little_output_diversity(self):
        probe = evidence.read(REPORTS / "probe-1310720-after.json")
        ids = [s["token"] for b in probe["branches"] for s in b["scores"]]
        self.assertEqual((len(ids), len(set(ids)), ids.count(271)), (12, 5, 6))

    def test_reference_checkpoint_reopens_only_committed_rows(self):
        n, depth = 1310720, 11
        report = evidence.read(REPORTS / "inspect-1310720-layer-11.json")
        state, key = evidence.snapshot(REPORTS / "journal-1310720-layer-11.json")
        build, build_key = evidence.snapshot(REPORTS / f"seg-{n}.json")
        self.assertEqual(report["journal_sha256"], key)
        self.assertEqual(report["checkpoint_sha256"], state["sha256"])
        self.assertEqual(report["checkpoint_bytes"], (262144 + 43) * 3072)
        self.assertEqual(report["target"], n)
        self.assertEqual(report["completed_layers"], depth)
        self.assertEqual(report["inputs"], state["inputs"])
        self.assertEqual(report["inputs"]["build"], build_key)
        self.assertEqual(report["layer_seconds"], sum(state["times"]))
        audit = evidence.read(REPORTS / f"audit-{n}.json")
        self.assertEqual(state["times"], audit["layer_seconds"][:depth])
        self.assertEqual(state["hashes"], audit["layer_sha256"][:depth])
        self.assertEqual(state["hashes"], evidence.pairs(build["segments"][-1])[:depth])
        self.assertNotIn("reader_passed", report)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            journal = directory / "audit.json"
            journal.write_text(json.dumps(state))
            pending = directory / "pending.bf16"
            pending.write_bytes(b"unfinished")
            params = REPORTS, n, ROOT, NATIVE, directory
            with self.assertRaises(FileNotFoundError):
                evidence.inspect_checkpoint(*params)
            (directory / f"hidden-{depth}.bf16").write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "Invalid saved hidden rows"):
                evidence.inspect_checkpoint(*params)
            state["hashes"][-1].reverse()
            journal.write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError, "Mismatched reference checkpoint"):
                evidence.inspect_checkpoint(*params)
            self.assertEqual(pending.read_bytes(), b"unfinished")

    def test_published_reader_rows(self):
        previous, native = evidence.anchor(REPORTS, ROOT, NATIVE)
        for n in range(evidence.BASE + evidence.STEP, BUILT + 1, evidence.STEP):
            with self.subTest(prefix=n):
                build, key, records, last = measured(f"seg-{n}", "segmented_dense")
                evidence.check_build(build, previous, n, native)
                stats = evidence.build_measurements(build, records, last)
                if n in evidence.READBACKS:
                    disk, _, _, timing = measured(f"readback-{n}", "history_readback")
                    evidence.check_readback(disk, build, key)
                    self.assertGreaterEqual(timing["real_s"] + 0.01, disk["seconds"])
                probe, _, attempts, final = measured(f"probe-{n}-after", "packed_probe")
                self.assertEqual(probe["build_sha256"], key)
                evidence.check_reader(build, probe, n)
                queries = evidence.metrics(attempts)
                self.assertEqual(queries["incomplete"], [])
                self.assertLess(queries["observed_peak_bytes"], evidence.LIMIT)
                rows = probe["branches"]
                elapsed = probe["open_s"] + probe["suffix"]["seconds"]
                self.assertGreaterEqual(
                    final["real_s"] + 0.01, elapsed + sum(b["seconds"] for b in rows)
                )
                self.assertEqual(
                    cells("docs/full_reference.md", f"{n:,}"),
                    [
                        gb(stats["observed_peak_bytes"]),
                        gb(build["packed_bytes"]),
                        gb(queries["observed_peak_bytes"]),
                        f"{median(b['first_s'] for b in rows):.2f} s",
                        f"{median(b['seconds'] for b in rows):.2f} s",
                        f"{final['real_s']:.2f} s",
                    ],
                )
                previous = build

    def test_first_build_duration_conflict_is_visible(self):
        doc, _, records, final = measured("seg-1310720", "segmented_dense")
        stats = evidence.build_measurements(doc, records, final)
        self.assertEqual(len(stats["conflicts"]), 2)
        self.assertEqual(stats["observed_peak_bytes"], 1693223024)
        self.assertEqual(stats["external_peak_bytes"], 1688389192)
        self.assertEqual(stats["external_last_s"], 357.45)
        self.assertEqual(round(stats["last_process_s"], 2), 19116.68)
        self.assertEqual(round(stats["layer_seconds"], 2), 19087.71)
        monitor = evidence.read(REPORTS / "seg-1310720-monitor.json")
        self.assertEqual(monitor["job"], "seg-1310720")
        intervals = monitor["deltas_s"]
        self.assertEqual(len(intervals), 1272)
        self.assertTrue(all(type(v) is int and v > 0 for v in intervals))
        self.assertEqual((sum(intervals), max(intervals)), (46624, 27494))
