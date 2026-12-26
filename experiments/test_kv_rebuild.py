"""CPU checks and opt-in Apple Silicon session round trips."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from dense_archive import cache_file
from kv_rebuild import BUDGET, PAGE, PageIndex, Session, text_files
from native import LAYERS


class Pages(unittest.TestCase):
    def test_cross_page_selection_and_draft(self):
        ids = np.arange(45 * PAGE, dtype=np.uint32)
        idx = PageIndex(ids, None)
        query = ids[18 * PAGE - 2 : 18 * PAGE + 3].tolist()
        pages = idx.select(query)
        self.assertEqual(len(pages), BUDGET)
        self.assertEqual(pages, sorted(set(pages)))
        self.assertTrue({0, 17, 18, 41, 42, 43, 44}.issubset(pages))
        self.assertEqual(
            idx.propose(query, 4), list(range(18 * PAGE + 3, 18 * PAGE + 7))
        )
        self.assertEqual(idx.propose(ids[-6:].tolist(), 4), [])
        self.assertEqual(idx.propose([-1, 0, 1], 2), [])
        self.assertEqual(idx.passage(query, 29), [])

    def test_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("keep")
            (root / ".secret.py").write_text("drop")
            (root / "link.py").symlink_to(root / ".secret.py")
            self.assertEqual(text_files(root), "\n# a.py\nkeep\n")

    def test_paged_read_order_partial_tail(self):
        from types import SimpleNamespace

        n = PAGE * 20 + 13
        idx = PageIndex(np.arange(n, dtype=np.uint32), None)
        pages = idx.select([5001, 5002, 5003])
        selected = np.concatenate(
            [np.arange(i * PAGE, min(n, (i + 1) * PAGE)) for i in pages]
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SimpleNamespace(root=root, size=n, bytes_read=0)
            for j, k in enumerate("kv"):
                data = np.broadcast_to(
                    (np.arange(2 * n, dtype="<u2") + j).reshape(2, n, 1), (2, n, 128)
                )
                data.tofile(cache_file(root, 0, k))
            with patch("kv_rebuild.LAYERS", 1):
                (c,) = idx.load(store, [5001, 5002, 5003])
                self.assertEqual(c.offset, n)
                self.assertEqual(c.local.offset, len(selected))
                for j, v in enumerate([c.local.keys, c.local.values]):
                    for h in range(2):
                        np.testing.assert_array_equal(
                            np.array(v.view(mx.uint16))[0, h, :, 0],
                            selected + n * h + j,
                        )
                self.assertEqual(store.bytes_read, len(selected) * 1024)
                cache_file(root, 0, "k").write_bytes(b"")
                with self.assertRaises(ValueError):
                    idx.load(store, [5001, 5002, 5003])

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires Qwen weights")
    def test_private_session(self):
        from mlx_lm.models.cache import KVCache

        from experiment import encode

        mx.set_cache_limit(16 << 20)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = root / "input.md"
            text.write_text("The color for code ZX771818 is blue.\n" * 85)
            s = Session().ingest(text)
            s.save_session(root / "saved")
            prompt = "The color for code ZX771818 is"
            q = encode(s.tok, prompt)
            cache = [KVCache() for _ in range(LAYERS)]
            for block in range(0, len(s.ids), 512):
                mx.eval(s.net(mx.array(s.ids[block : block + 512])[None], cache=cache))
            stock = s.net(mx.array(q)[None], cache=cache)
            z = s.net.embed_tokens.as_linear(stock[:, -1:, :])
            disk = s.forward(s.start(q, 1), q)
            self.assertTrue(mx.array_equal(z, disk).item())
            self.assertFalse(s.contains("ZX77"))
            self.assertTrue(s.contains("ZX771818"))
            self.assertIsNone(s.ask(prompt, require="absent"))
            self.assertEqual(len(s.evidence("ZX771818", "color")), 85)
            self.assertEqual(s.evidence("ZX771818", "city"), [])
            self.assertIsNone(s.ask(prompt, require="ZX771818", field="city"))
            with self.assertRaises(ValueError):
                s.ask(prompt, field="city")
            with self.assertRaises(ValueError):
                s.generate(q, 131072)
            expected = s.generate(q, 6, False)[0]
            s.mode = "verified"
            s.open(root / "saved")
            self.assertEqual(s.generate(q, 6, False)[0], expected)
            with patch.object(s.index, "propose", side_effect=lambda x, n: [0] * n):
                self.assertEqual(s.generate(q, 6, False)[0], expected)
            cache_file(root / "saved", 3, "v").write_bytes(b"X")
            with self.assertRaises(ValueError):
                s.open(root / "saved")

    @unittest.skipUnless(os.getenv("CHECK_READER_ROOT"), "Needs benchmark sessions")
    def test_copy_verification(self):
        from experiment import encode
        from kv_benchmark import FIRST, LAST, SEED, SPEED

        mx.set_cache_limit(16 << 20)
        root = Path(os.environ["CHECK_READER_ROOT"])
        for n in (FIRST, LAST):
            s = Session(mode="verified").open(root / f"{n}-{SEED}" / "session")
            for q in [encode(s.tok, SPEED), s.ids[5120:5140].tolist()]:
                s.mode = "verified"
                proposed, _, read = s.generate(q, 6, False)
                s.mode = "exact"
                reference, _, baseline = s.generate(q, 6, False)
                self.assertEqual(proposed, reference)
                self.assertLessEqual(read, baseline)
                self.assertEqual(baseline, 6 * n * 28672)
            del s


class SavedTrials(unittest.TestCase):
    def read(self, n, mode):
        root = Path(__file__).resolve().parents[1] / "runs/reader"
        return json.loads((root / f"{mode}-{n}.json").read_bytes())

    def test_guards(self):
        from kv_benchmark import checks

        base, fast = (self.read(65536, m) for m in ("stock", "grounded"))
        for field in ("weights_sha256", "input_sha256", "manifest_sha256", "seed"):
            with self.assertRaises(ValueError):
                checks(base, {**fast, field: None})
        for field, invalid in (
            ("peak_bytes", 5_000_000_000),
            ("first_s", 2),
            ("decode_tps", 9),
            ("kv_file_bytes_read", 500_000_000),
        ):
            self.assertFalse(all(checks(base, {**fast, field: invalid}).values()))
        fast["answers"][0]["token"] = -1
        self.assertFalse(checks(base, fast)["all_original_facts"])
        fast["answers"][0]["prompt_sha256"] = ""
        with self.assertRaises(ValueError):
            checks(base, fast)

    def test_paired_reports(self):
        from kv_benchmark import checks, compare

        for n, size, original, missing, reverse, agreement, prefix in (
            (65536, 16, 16, 4, 6, 63, 28),
            (130560, 32, 9, 0, 8, 43, 9),
        ):
            stock, fast = (self.read(n, m) for m in ("stock", "grounded"))
            self.assertTrue(all(checks(stock, fast).values()))
            c = compare(stock, fast)
            self.assertEqual(c["logit_matches"], 0)
            self.assertEqual(c["code_agreement"], agreement)
            self.assertEqual(c["common_generated_prefix"], prefix)
            self.assertEqual(fast["counts"]["missing"], [missing, 8])
            self.assertEqual(fast["kv_file_bytes_read"], PAGE * BUDGET * 28672)
            self.assertEqual(
                fast["qa_reads"], len(fast["answers"]) * fast["kv_file_bytes_read"]
            )
            self.assertEqual(
                sum(stock["counts"][k][0] for k in ("color", "city", "reworded")),
                original,
            )
            prompts = []
            for item in (stock, fast):
                self.assertEqual(item["tokens"], n)
                self.assertEqual(item["kv_disk_bytes"], n * 28672)
                self.assertEqual(len(item["stream"]), 256)
                self.assertAlmostEqual(
                    item["decode_tps"], 255 / (item["seconds"] - item["first_s"])
                )
                for kind, pair in item["counts"].items():
                    rows = [a for a in item["answers"] if a["kind"] == kind]
                    self.assertEqual(
                        pair,
                        [sum(a["expected"] == a["token"] for a in rows), len(rows)],
                    )
                extra = self.read(n, "stress-" + item["mode"])
                self.assertEqual(extra["manifest_sha256"], item["manifest_sha256"])
                self.assertEqual(len(extra["evidence"]), 3 * size)
                self.assertTrue(
                    all(
                        e["matched"] and e["lines"] == int(e["field"] != "driver")
                        for e in extra["evidence"]
                    )
                )
                prompts.append(
                    [(a["prompt_sha256"], a["expected"]) for a in extra["answers"]]
                )
            self.assertEqual(prompts[0], prompts[1])
            for kind, hits in (
                ("two_records", 8),
                ("hyphen", 8),
                ("reverse", reverse),
                ("absent_field", 2 if n == 65536 else 0),
            ):
                rows = [a for a in extra["answers"] if a["kind"] == kind]
                self.assertEqual(len(rows), 8)
                self.assertEqual(sum(a["expected"] == a["token"] for a in rows), hits)
