"""Cross-check published dense extension tables without model weights or MLX."""

import unittest
from statistics import median

import attention_evidence as evidence
from test_benchmark_tables import cells, gb

REPORTS = evidence.RUNS / "research"
NATIVE = evidence.RUNS / "overnight/native-reference.json"
ROOT = evidence.RUNS / "overnight/million-build.json"
BUILT = 1310720


def measured(name, source):
    doc, key = evidence.snapshot(REPORTS / (name + ".json"))
    records, final = evidence.attempts(REPORTS, name, key, source)
    return doc, key, records, final


class DenseResults(unittest.TestCase):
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
