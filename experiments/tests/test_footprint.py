"""Check the versioned macOS peak field against a separate process measurement."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import footprint


class FootprintTests(unittest.TestCase):
    def test_no_substitute_for_other_platforms(self):
        with patch.object(footprint.sys, "platform", "linux"):
            self.assertIsNone(footprint.peak_bytes())

    @unittest.skipUnless(sys.platform == "darwin", "requires Darwin rusage")
    def test_lifetime_maximum_survives_release(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "peak.time"
            script = """
from footprint import peak_bytes
import mmap
start=peak_bytes()
with mmap.mmap(-1,32<<20) as m:
    for i in range(0,len(m),4096):
        m[i]=1
    peak=peak_bytes()
print(start,peak,peak_bytes())
"""
            stats = subprocess.check_output(
                [
                    "/usr/bin/time",
                    "-lo",
                    str(report),
                    sys.executable,
                    "-B",
                    "-c",
                    script,
                ],
                text=True,
                cwd=Path(__file__).resolve().parents[1],
            )
            first, high, after = map(int, stats.split())
            rows = report.read_text().splitlines()
            (final,) = (
                int(r.split()[0]) for r in rows if r.endswith("peak memory footprint")
            )
            self.assertGreaterEqual(high - first, 28 << 20)
            self.assertGreaterEqual(after, high)
            self.assertGreaterEqual(final, after)
            self.assertLess(final - after, 4 << 20)
