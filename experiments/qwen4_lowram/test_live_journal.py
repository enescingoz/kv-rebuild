"""Recovery, rollback, numerical fallback and interrupted-write checks."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .journal_report import FOLDER, matches, stats

try:
    import mlx.core as mx

    from . import live
    from . import live_journal as journal
except ImportError:
    mx = None


@unittest.skipIf(mx is None, "needs MLX")
class JournalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.meta = self.root / "live.json"
        self.net = SimpleNamespace(
            model=SimpleNamespace(
                layers=[SimpleNamespace(linear_attn=i) for i in range(40)]
            )
        )

        def transition(i, x, prompt, old):
            return (mx.array([i, 0]), mx.array([i, 1]))

        mock = patch.object(journal, "_apply", side_effect=transition)
        self.apply = mock.start()
        self.addCleanup(mock.stop)

    def cache(self, n):
        cc = [live.empty_cache(i) for i in range(40)]
        for i, c in enumerate(cc):
            if i in live.LAYERS:
                c.state = (
                    mx.full((1, 2, n, 256), i, dtype=mx.bfloat16),
                    mx.full((1, 2, n, 256), -i, dtype=mx.bfloat16),
                    mx.full((1, n, 128), i, dtype=mx.bfloat16),
                    mx.arange(n)[None],
                    mx.zeros((1, 1, n // 4, 128), dtype=mx.bfloat16),
                    4,
                )
            else:
                for j in range(len(c.cache)):
                    c[j] = mx.array([i, j])
        return cc

    def save(self, start, slot=0, *, bad=False):
        record = journal.Turn(self.net, self.cache(start), 4)
        x = mx.zeros((1, 4, 2048), dtype=mx.bfloat16)
        for i in journal.GDN:
            record.note(i, x)
        for i in journal.GDN:
            record.note(i, x)
        record.keep(2)
        self.assertEqual(record.length, 6)
        self.assertEqual(record.rows[1][-1].shape[1], 2)
        n = start + 6
        cc = self.cache(n)
        if bad:
            cc[0][1] = mx.array([0, 42])
        return live.checkpoint(
            self.root, None, cc, list(range(n)), 77, slot, journal=record
        )

    def opened(self, n):
        cc, tape, last, slot = live.restore(self.root, None, verify=True, net=self.net)
        self.assertEqual((tape, last, cc[3].offset), (list(range(n)), 77, n))
        return cc, slot

    def test_restart_and_fallback(self):
        self.save(0)
        self.assertEqual(json.loads(self.meta.read_bytes())["version"], 3)
        self.opened(6)
        self.save(6)
        self.opened(12)
        self.save(12, bad=True)
        self.assertEqual(json.loads(self.meta.read_bytes())["version"], 2)
        self.assertFalse(list(self.root.glob("live-step-*.safetensors")))
        cc, slot = self.opened(18)
        self.assertEqual(cc[0][1].tolist(), [0, 42])
        self.save(18, slot)
        self.assertEqual(json.loads(self.meta.read_bytes())["anchor"], 18)
        self.opened(24)

    def test_commit_interruption_and_corruption(self):
        self.save(0)
        previous = self.meta.read_bytes()
        with (
            patch.object(journal, "save_json", side_effect=OSError("interrupted")),
            self.assertRaises(OSError),
        ):
            self.save(6)
        self.assertEqual(previous, self.meta.read_bytes())
        self.opened(6)
        self.save(6)
        self.opened(12)
        saved = self.meta.read_bytes()
        record = json.loads(saved)
        for key, value in (("recovered_sha256", "bad"), ("count", 1234), ("steps", [])):
            self.meta.write_text(json.dumps({**record, key: value}))
            with self.assertRaises(ValueError):
                self.opened(12)
        self.meta.write_bytes(saved)
        with (self.root / "live-step-0.safetensors").open("ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "Damaged"):
            self.opened(12)

    def test_limit_and_disabled_recorder(self):
        self.save(0)
        with patch.object(journal, "MAX_STEPS", 10):
            self.save(6)
        self.assertEqual(json.loads(self.meta.read_text())["version"], 2)
        self.opened(12)
        record = journal.Turn(self.net, self.cache(0), 4)
        with self.assertRaises(RuntimeError), record.observe():
            record.note(0, mx.zeros((1, 328, 2048), dtype=mx.bfloat16))
            self.assertFalse(record.enabled)
            raise RuntimeError("test")
        self.assertEqual(self.net.model.layers[0].linear_attn, 0)
        self.assertFalse(record.rows)
        self.assertFalse(record.previous)


class ReportTest(unittest.TestCase):
    def test_saved(self):
        for prefix in [0, 491520]:
            report = json.loads((FOLDER / f"journal-{prefix}.json").read_bytes())
            self.assertEqual(report["prefix"], prefix)
            with self.assertRaises(ValueError):
                matches({**report, "prefix_sha256": "0" * 64})
            result = stats(report)
            self.assertEqual(result["predictions"], 231 if prefix else 86)
            self.assertEqual(
                result["snapshot"]["process_writes"], 342093824 if prefix else 339898368
            )
            self.assertEqual(
                result["compact"]["process_writes"], 57610240 if prefix else 38137856
            )
            self.assertLess(
                result["compact"]["save_bytes"], result["snapshot"]["save_bytes"]
            )
            self.assertTrue(any(row["compact"]["rejected"] for row in report["turns"]))
            for key in (
                "write_bytes",
                "appended_bytes",
                "passes",
                "payload_bytes",
                "version",
                "state_sha256",
                "ids_sha256",
                "prediction_sha256",
            ):
                row = copy.deepcopy(report)
                row["turns"][0]["compact"][key] = -1
                with self.subTest(key=key), self.assertRaises(ValueError):
                    matches(row)
