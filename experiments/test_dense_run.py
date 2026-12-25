"""Fail closed on missing measurements, stale output or incomplete comparisons."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dense_run import (
    FULL,
    MILLION,
    NATIVE,
    STAGED,
    boundaries,
    check_anchor,
    digest,
    locked,
    peak,
    read,
    run_step,
    summarize,
)

HERE = Path(__file__).resolve().parents[1] / "runs" / "research"
STOCK = HERE.parent / "overnight/native-reference.json"


class DenseRunTests(unittest.TestCase):
    def test_schedule(self):
        cfg = {"target": FULL, "reserve_gb": 24, "root": digest(STOCK)}
        stops = boundaries(cfg, NATIVE, True, None)
        self.assertEqual(stops, range(524288, FULL + 1, 262144))
        self.assertEqual(len([n for n in stops if n > MILLION]), 12)
        for settings, size, anchored, stop in (
            (cfg, 1024, True, MILLION),
            (cfg, NATIVE, False, MILLION),
            (cfg, NATIVE, True, MILLION - 262144),
            (cfg, NATIVE, True, FULL + 262144),
            (cfg, NATIVE, True, MILLION + NATIVE),
            (dict(cfg, root="bad"), NATIVE, True, None),
            (dict(cfg, reserve_gb=0), NATIVE, True, None),
            (dict(cfg, target=MILLION), NATIVE, True, None),
        ):
            with self.assertRaises(ValueError):
                boundaries(settings, size, anchored, stop)

    def test_published_anchor(self):
        report = read(HERE / "prefix-audit-1048576.json")
        pairs = [
            (HERE / f"seg-{n}.json", HERE / f"probe-{n}-after.json")
            for n in (524288, 786432, MILLION)
        ]
        check_anchor(report, pairs, digest(STOCK))
        for item, key, value in (
            (report, "layers_verified", 27),
            (report, "control_sha256", digest(STOCK)),
            (report, "packed_read", 1),
            (report["prefixes"][1], "probe_sha256", digest(pairs[0][1])),
            (report["prefixes"][2], "predictions", 11),
        ):
            old = item[key]
            item[key] = value
            with self.assertRaises(ValueError):
                check_anchor(report, pairs, digest(STOCK))
            item[key] = old

    def test_anchored_resume_and_handoff(self):
        """Exercise real receipts with saved prefix reports and simulated extensions."""
        from attention_evidence import verify
        from test_attention_evidence import TIMING, fixture

        calls = []
        first, second = 1310720, 1572864

        def child(cmd, check):
            self.assertTrue(check)
            name = cmd[2].name.split(".")[0]
            calls.append(name)
            source = fake / (name + ".json")
            if not source.exists():
                source = HERE / (name + ".json")
            if name.startswith("audit-"):
                anchor = (
                    STAGED if name == f"audit-{first}" else root / f"audit-{first}.json"
                )
                self.assertEqual(cmd[cmd.index("--anchor") + 1], anchor)
                self.assertIn("--direct", cmd)
            if name.startswith("probe-"):
                self.assertIn("--uncached", cmd)
                self.assertIn("--after", cmd)
                self.assertNotIn("--prefetch", cmd)
            if name == f"chain-{second}":
                self.assertEqual(cmd.count("--link"), 2)
            cmd[-1].write_bytes(source.read_bytes())
            cmd[2].write_text(TIMING)

        with (
            tempfile.TemporaryDirectory() as work,
            tempfile.TemporaryDirectory() as inputs,
            patch("dense_run.subprocess.run", side_effect=child),
        ):
            root, fake = Path(work), Path(inputs)
            fixture(fake, second)

            def resume(n):
                return locked(root, STOCK, FULL, 24, anchored=True, through=n)

            self.assertEqual(resume(MILLION)["boundaries"], [])
            self.assertEqual(len(calls), 8)
            self.assertEqual(resume(first)["through"], first)
            self.assertFalse(verify(root, first)["full_4m_reader_passed"])
            saved = resume(second)
            self.assertEqual(resume(second), saved)
            self.assertEqual(len(calls), 19)
            self.assertEqual(calls.count(f"readback-{first}"), 1)
            self.assertEqual(
                verify(root, second)["independent_rows_after_anchor"], 524288
            )
            with self.assertRaisesRegex(ValueError, "shorten"):
                resume(first)
            with self.assertRaisesRegex(ValueError, "settings changed"):
                locked(root, STOCK, FULL, 24)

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

    def test_restart_between_report_and_receipt(self):
        original = Path.replace

        def child(cmd, check):
            self.assertTrue(check)
            cmd[2].write_text("10.00 real\n1700 peak memory footprint\n")
            cmd[-1].write_text('{"layer":28}')

        def interrupt(source, target):
            if target.name == stop:
                raise InterruptedError
            return original(source, target)

        for stop, corrupt in (
            ("job.json", False),
            ("job.receipt", False),
            ("job.receipt", True),
        ):
            with (
                self.subTest(stop=stop, corrupt=corrupt),
                tempfile.TemporaryDirectory() as d,
                patch("dense_run.subprocess.run", side_effect=child) as launch,
            ):
                root = Path(d)
                args = root, "job", "hidden_audit", ["--require-all"]
                with (
                    patch.object(Path, "replace", new=interrupt),
                    self.assertRaises(InterruptedError),
                ):
                    run_step(*args)
                self.assertTrue((root / "job.new").exists())
                if corrupt:
                    (root / "job.json").write_text("{}")
                    with self.assertRaisesRegex(ValueError, "changed after completion"):
                        run_step(*args)
                    self.assertFalse((root / "job.receipt").exists())
                else:
                    output, peaks = run_step(*args)
                    self.assertEqual(read(output), {"layer": 28})
                    self.assertEqual(list(peaks.values()), [1700])
                    self.assertTrue((root / "job.receipt").exists())
                    self.assertFalse((root / "job.new").exists())
                launch.assert_called_once()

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
