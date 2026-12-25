"""Fail closed on missing measurements, stale output or incomplete comparisons."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dense_run import peak, read, run_step, summarize

HERE = Path(__file__).resolve().parents[1] / "runs" / "research"


class DenseRunTests(unittest.TestCase):
    def test_timings(self):
        self.assertEqual(
            peak(HERE / "disk-anchor.time"),
            int((HERE / "disk-anchor.time").read_text().splitlines()[-1].split()[0]),
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "job.time"
            for text in (
                "",
                "123 maximum resident set size",
                "0 peak memory footprint",
                "27 peak memory footprint\n28 peak memory footprint",
            ):
                p.write_text(text)
                with self.assertRaises(ValueError):
                    peak(p)

    def test_receipt_and_incomplete_attempt(self):
        def child(cmd, check):
            self.assertTrue(check)
            cmd[2].write_text("2048 peak memory footprint\n")
            cmd[-1].write_text('{"ok":true}')

        with (
            tempfile.TemporaryDirectory() as d,
            patch("dense_run.subprocess.run", side_effect=child) as run,
        ):
            root = Path(d)
            (root / "check.early.time").touch()
            args = root, "check", "hidden_audit", ["--require-all"]
            out, times = run_step(*args)
            self.assertTrue(read(out)["ok"])
            self.assertEqual([None, 2048], sorted(times.values(), key=bool))
            self.assertEqual(run_step(*args), (out, times))
            run.assert_called_once()
            with self.assertRaises(ValueError):
                run_step(*args[:3], [])
            out.write_text("{}")
            with self.assertRaises(ValueError):
                run_step(*args)

    def test_summary(self):
        build = read(HERE / "segment-smoke.json")
        p = read(HERE / "probe-2048-after.json")
        a = read(HERE / "disk-anchor.json")
        h = {
            "raw_final_rows": 1024,
            "tokens": 2048,
            "anchor": 1024,
            "sha256": {"checkpoint": a["hidden_file_sha256"]},
        }
        p["uncached_workers"] = 4

        def report():
            return summarize(build, p, a, h, 1024, 2048)

        self.assertEqual(report()["matched_logits"], 1823232)
        for item, key, value in (
            (a, "passed", False),
            (a, "row_storage", "ram"),
            (a, "direct_buffer", False),
            (h, "raw_final_rows", 1023),
            (p, "uncached_workers", 1),
            (p["branches"][1], "packed_bytes_read", 0),
            (p["branches"][2]["scores"][3], "hidden_sha256", "edited"),
        ):
            old = item[key]
            item[key] = value
            with self.assertRaises(ValueError):
                report()
            item[key] = old
