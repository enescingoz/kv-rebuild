"""Cross-check published dense extension tables without model weights or MLX."""

import json
import tempfile
import unittest
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from statistics import median

import attention_evidence as evidence
import hidden_layers
from test_benchmark_tables import cells, gb

REPORTS = evidence.RUNS / "research"
NATIVE = evidence.RUNS / "overnight/native-reference.json"
ROOT = evidence.RUNS / "overnight/million-build.json"
BUILT = 2097152
VERIFIED = 2097152
WEIGHTS = 3_087_428_608  # BF16 tensor bytes checked in test_results.


def measured(name, source):
    doc, key = evidence.snapshot(REPORTS / (name + ".json"))
    records, final = evidence.attempts(REPORTS, name, key, source)
    return doc, key, records, final


class DenseResults(unittest.TestCase):
    def test_readme_full_attention(self):
        report = evidence.verify(REPORTS, VERIFIED)
        for row in report["boundaries"]:
            with self.subTest(prefix=row["tokens"]):
                self.assertEqual(
                    row["packed_bytes"], row["packed_bytes_per_prediction"]
                )
                self.assertEqual(
                    row["raw_kv_bytes"], row["tokens"] * 28 * 2 * 128 * 2 * 2
                )
                self.assertEqual(
                    cells("README.md", f"{row['tokens']:,} · Full"),
                    [
                        gb(WEIGHTS + row["raw_kv_bytes"]),
                        gb(row["query_process_peak_bytes"]),
                        gb(row["packed_bytes"]) + " KV on disk",
                    ],
                )
        row = report["boundaries"][-1]
        layers = row["matched_kv_digests"] // 2
        results = cells("README.md", "Full attention")[0]
        for result in (
            f"{layers}/28",
            f"{row['matched_predictions']}/12",
            f"{row['matched_logits']:,} logits",
            f"{row['median_first_s']:.2f} s",
            f"{row['median_following_tok_s']:.3f} tok/s",
            gb(row["packed_bytes_per_prediction"]),
        ):
            with self.subTest(result=result):
                self.assertIn(result, results)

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
            _, result = cells("docs/benchmarks.md", f"{n:,} tokens")
            for item in (
                f"{row['matched_kv_digests']}/56 K/V digests",
                f"{row['matched_raw_hidden_rows']:,}/{evidence.STEP:,}",
                f"{row['matched_predictions']}/12",
            ):
                self.assertIn(item, result)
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

    def test_2m_hidden_states_across_all_layers(self):
        n = 2097152
        saved = evidence.read(REPORTS / f"layers-{n}.json")
        samples = saved["intermediate_layers"]
        self.assertEqual(saved, hidden_layers.report(REPORTS, n, samples))
        self.assertEqual(saved["anchor_tokens"], n - evidence.STEP)
        self.assertEqual(len(samples), 27)
        self.assertEqual(len({h for s in samples for h in s["segments_sha256"]}), 54)
        self.assertEqual(saved["prompt_rows_excluded_per_layer"], 43)
        for label, count in (
            ("Layers 1–27", saved["intermediate_rows"]),
            ("Layer 28", saved["final_rows"]),
            ("All 28 layers", 28 * evidence.STEP),
        ):
            self.assertEqual(
                cells("docs/full_reference.md", label),
                [f"{count:,}", f"{count * saved['bf16_values_per_row']:,}"],
            )
        build = evidence.read(REPORTS / f"seg-{n}.json")
        audit = evidence.read(REPORTS / f"audit-{n}.json")
        # Both segments have the same shape. Detect a reversal at any depth.
        for layer in range(len(samples)):
            with self.subTest(layer=layer + 1):
                changed = deepcopy(samples)
                changed[layer]["segments_sha256"].reverse()
                with self.assertRaisesRegex(ValueError, "Wrong journal or segment"):
                    hidden_layers.compare(build, audit, changed)

    def test_first_extension_has_little_output_diversity(self):
        probe = evidence.read(REPORTS / "probe-1310720-after.json")
        ids = [s["token"] for b in probe["branches"] for s in b["scores"]]
        self.assertEqual((len(ids), len(set(ids)), ids.count(271)), (12, 5, 6))

    def test_queries_without_history(self):
        """Each dispatch sees only new rows, yet reads the complete packed prefix."""
        n = 2097152
        trace = evidence.read(REPORTS / f"trace-{n}.json")
        build = evidence.read(REPORTS / f"seg-{n}.json")
        audit, key = evidence.snapshot(REPORTS / f"audit-{n}.json")
        self.assertEqual(trace["prefix"], n)
        self.assertEqual(trace["reference_sha256"], key)
        self.assertEqual(trace["manifest_sha256"], build["manifest_sha256"])
        for observed, branch in zip(trace["branches"], audit["branches"], strict=True):
            width = branch["input_tokens"]
            self.assertEqual(
                observed,
                {
                    "prefix": n,
                    "positions": [[n, width]] + [[n + width + i, 1] for i in range(3)],
                    "scores": branch["scores"],
                    "projections": 4 * 28,
                    "head_reads": 4 * 56,
                    "packed_bytes_read": 4 * build["packed_bytes"],
                    "read_bytes": 4 * evidence.ROW * n,
                },
            )
        rows = trace["branches"]
        timing = REPORTS / f"trace-{n}.time"
        self.assertLess(evidence.peak(timing), evidence.LIMIT)
        self.assertIn(
            f"[{timing.read_text().split()[0]} s](../runs/research/{timing.name})",
            (REPORTS.parents[1] / "docs/attention_checks.md").read_text(),
        )
        self.assertEqual(
            cells("docs/attention_checks.md", f"No tape at {n:,}"),
            [
                str(sum(w for b in rows for _, w in b["positions"])),
                str(sum(b["head_reads"] for b in rows)),
                gb(sum(b["packed_bytes_read"] for b in rows)),
                gb(sum(b["read_bytes"] for b in rows)),
                gb(evidence.peak(timing)),
            ],
        )

    def test_same_id_and_shape_cannot_hide_mixed_predictions(self):
        """Isolate score checks from filenames, report hashes and token choice."""
        for n, expected in ((1310720, 13), (1572864, 2), (1835008, 7), (2097152, 2)):
            with self.subTest(prefix=n):
                self.assertEqual(self.check_prediction_swaps(n), expected)

    def check_prediction_swaps(self, n):
        build = evidence.read(REPORTS / f"seg-{n}.json")
        probe = evidence.read(REPORTS / f"probe-{n}-after.json")
        audit = evidence.read(REPORTS / f"audit-{n}.json")
        hidden = evidence.read(REPORTS / f"hidden-{n}.json")
        args = hidden, n - evidence.STEP, n
        evidence.summarize(build, probe, audit, *args)
        rows = [s for b in audit["branches"] for s in b["scores"]]
        fields = ("token", "hidden_elements", "logits_elements")
        pairs = 0
        for i, j in combinations(range(len(rows)), 2):
            if any(rows[i][k] != rows[j][k] for k in fields):
                continue
            pairs += 1
            for key in ("hidden_sha256", "logits_sha256"):
                with self.subTest(first=i, second=j, key=key):
                    self.assertNotEqual(rows[i][key], rows[j][key])
                    mixed = deepcopy(audit)
                    scores = [s for b in mixed["branches"] for s in b["scores"]]
                    scores[i][key], scores[j][key] = scores[j][key], scores[i][key]
                    with self.assertRaisesRegex(ValueError, "Incomplete comparison"):
                        evidence.summarize(build, probe, mixed, *args)
        return pairs

    def test_reject_each_stale_key_or_value_independently(self):
        """Replace one tensor at a time with the same layer from the prior segment."""
        report = evidence.verify(REPORTS, VERIFIED)
        parent = report["root_sha256"]
        for row in report["boundaries"]:
            n = row["tokens"]
            build = evidence.read(REPORTS / f"seg-{n}.json")
            audit = evidence.read(REPORTS / f"audit-{n}.json")
            hidden = evidence.read(REPORTS / f"hidden-{n}.json")
            args = hidden, n, parent, row["sha256"], report["native_sha256"]
            evidence.check_reference(build, audit, *args)
            for layer, pair in enumerate(evidence.pairs(build["segments"][-2])):
                for index, stale in enumerate(pair):
                    with self.subTest(prefix=n, layer=layer, tensor="KV"[index]):
                        mixed = deepcopy(audit)
                        mixed["layer_sha256"][layer][index] = stale
                        with self.assertRaisesRegex(ValueError, "Invalid full-width"):
                            evidence.check_reference(build, mixed, *args)
            parent = row["sha256"]["audit"]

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
                    self.assertEqual(
                        cells("docs/full_reference.md", f"Disk check at {n:,}"),
                        [
                            str(len(build["segments"])),
                            gb(disk["packed_bytes"]),
                            gb(disk["decoded_bytes"]),
                            f"{disk['cumulative_digests']:,}/{56 * len(build['segments']):,}",
                            f"{timing['real_s']:.2f} s",
                            gb(timing["peak_bytes"]),
                        ],
                    )
                probe, _, attempts, final = measured(f"probe-{n}-after", "packed_probe")
                self.assertEqual(probe["build_sha256"], key)
                evidence.check_reader(build, probe, n)
                queries = evidence.metrics(attempts)
                self.assertEqual(queries["incomplete"], [])
                self.assertLess(queries["observed_peak_bytes"], evidence.LIMIT)
                rows = probe["branches"]
                rate = median(3 / (b["seconds"] - b["first_s"]) for b in rows)
                if n <= VERIFIED:
                    report = evidence.read(REPORTS / f"attention-{n}.json")
                    self.assertEqual(
                        rate, report["boundaries"][-1]["median_following_tok_s"]
                    )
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
                        f"{rate:.3f} tok/s",
                        f"{final['real_s']:.2f} s",
                    ],
                )
                self.assertEqual(
                    cells("docs/full_reference.md", f"After {n:,} tokens"),
                    [
                        gb(WEIGHTS + n * evidence.ROW),
                        f"{rows[0]['packed_bytes_read'] // 4:,}",
                        f"{rows[0]['read_bytes'] // 4:,}",
                        f"{probe['open_s']:.2f} s",
                        f"{probe['suffix']['seconds']:.2f} s",
                        f"{sum(b['seconds'] for b in rows):.2f} s",
                    ],
                )
                previous = build

    def test_2m_first_request_includes_integrity_checks(self):
        n = 2097152
        build, key = evidence.snapshot(REPORTS / f"seg-{n}.json")
        probe, _, _, timing = measured(f"probe-{n}-after", "packed_probe")
        self.assertEqual(probe["build_sha256"], key)
        evidence.check_reader(build, probe, n)
        # PackedArchive hashes each file before the probe starts counting decodes.
        packed = build["packed_bytes"]
        check = probe["suffix"]
        first = probe["branches"][0]
        first_read, remainder = divmod(first["packed_bytes_read"], len(first["scores"]))
        self.assertEqual((first_read, remainder), (packed, 0))
        setup = probe["open_s"] + check["seconds"]
        setup_reads = packed + check["packed_bytes_read"]
        total = setup + sum(b["seconds"] for b in probe["branches"])
        reads = setup_reads + sum(b["packed_bytes_read"] for b in probe["branches"])
        self.assertEqual(reads, 14 * packed)
        self.assertLessEqual(total, timing["real_s"] + 0.01)
        for label, seconds, size in (
            ("Open and checksum every file", probe["open_s"], packed),
            (
                "Check the last 512 positions",
                check["seconds"],
                check["packed_bytes_read"],
            ),
            ("First step of prompt 1", first["first_s"], first_read),
            (
                "Through the first prediction",
                setup + first["first_s"],
                setup_reads + first_read,
            ),
            ("Through all 12 predictions", total, reads),
        ):
            self.assertEqual(
                cells("docs/full_reference.md", label),
                [f"{seconds:.2f} s", gb(size)],
            )

    def test_resumed_2m_build_counts_both_processes(self):
        doc, _, records, final = measured("seg-2097152", "segmented_dense")
        stats = evidence.build_measurements(doc, records, final)
        self.assertEqual(stats["conflicts"], [])
        self.assertEqual(len(records), 2)
        self.assertEqual(final["real_s"], 14316.23)
        self.assertAlmostEqual(sum(row["real_s"] for row in records.values()), 19399.25)
        self.assertEqual(stats["observed_peak_bytes"], 2306427376)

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
