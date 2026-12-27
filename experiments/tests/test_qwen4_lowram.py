"""Offline Qwen4 evidence, cache round trips and negative controls."""

import json
import unittest
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from qwen4_lowram.audit import compare_predictions, compare_states
from qwen4_lowram.certificate import verify
from qwen4_lowram.history import (
    append,
    check_span,
    packed,
    path_for,
    read_tokens,
    restore_kv,
    tokens,
)
from qwen4_lowram.pack import compact_mask, destinations

ROOT = Path(__file__).resolve().parents[2] / "runs/qwen4"


def read(n, name):
    return json.loads((ROOT / str(n) / f"{name}.json").read_bytes())


class ArchiveTest(unittest.TestCase):
    def test_high_token_round_trip_and_tamper(self):
        ids = np.array([0, 17, 248046, 248319, 200000], dtype="<u4")
        with TemporaryDirectory() as root:
            info = tokens(root, ids)
            np.testing.assert_array_equal(ids, read_tokens(root, info))
            with self.assertRaises(ValueError):
                tokens(root, np.array([248320]))
            with self.assertRaises(ValueError):
                tokens(root, ids[::-1])
            f = Path(root) / "ids-5.zlib"
            f.write_bytes(f.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                read_tokens(root, info)

    def test_packed_range_resume_corruption(self):
        rng = np.random.default_rng(917)
        k, v = rng.integers(0, 65536, size=(2, 1, 2, 20, 256), dtype="<u2")
        with TemporaryDirectory() as root:
            first = append(root, 3, "kv", 0, 8, [packed(k[:, :, :8], v[:, :, :8])])
            last = append(root, 3, "kv", 8, 20, [packed(k[:, :, 8:], v[:, :, 8:])])
            check_span(root, 3, "kv", 0, 8, first)
            check_span(root, 3, "kv", 8, 20, last)
            a, b = np.zeros_like(k), np.zeros_like(v)
            restore_kv(root, 3, a, b, 20)
            np.testing.assert_array_equal(a, k)
            np.testing.assert_array_equal(b, v)
            with path_for(root, 3, "kv").open("r+b") as f:
                raw = f.read(1)
                f.seek(0)
                f.write(bytes([raw[0] ^ 1]))
            with self.assertRaises(ValueError):
                check_span(root, 3, "kv", 0, 8, first)
            check_span(root, 3, "kv", 8, 20, last)


class LayoutTest(unittest.TestCase):
    def test_same_partial_same_order(self):
        rng = np.random.default_rng(77)
        for length in (4096, 65537, 131074, 1000003):
            visible = np.sort(rng.choice(length // 4, size=512, replace=False))
            if length % 4:
                visible = np.append(visible, length // 4)
            source, full = compact_mask(visible, length, compact=False)
            target, mask = compact_mask(visible, length)
            np.testing.assert_array_equal(source % 64, target % 64)
            np.testing.assert_array_equal(np.flatnonzero(full), source)
            np.testing.assert_array_equal(np.flatnonzero(mask), np.sort(target))
            self.assertGreaterEqual(len(mask), 4096)
            for partial in range(64):
                self.assertTrue(np.all(np.diff(target[target % 64 == partial]) > 0))
            self.assertFalse(np.array_equal(source % 64, np.arange(source.size) % 64))

    def test_hot_lane_and_bad_inputs(self):
        blocks = np.arange(512) * 16
        dest, n = destinations(blocks, 65536)
        self.assertEqual(n, 32768)
        np.testing.assert_array_equal(dest, blocks)
        for invalid in ([], [-1], [0, 0], [1, 0], [1024]):
            with self.assertRaises(ValueError):
                destinations(invalid, 4096)
        with self.assertRaises(ValueError):
            destinations([0, 1], 4095)


class EvidenceTest(unittest.TestCase):
    def test_direct(self):
        q, ref, proof, snapshot = [
            read(65536, k) for k in ["query", "direct", "audit", "prefix"]
        ]
        self.assertEqual(q["checkpoint_sha256"], snapshot["checkpoint_sha256"])
        self.assertEqual(compare_states(snapshot, ref), proof["direct_prefix"])
        self.assertEqual(compare_predictions(q, ref), proof["direct_question"])
        self.assertEqual(
            proof["direct_prefix"],
            {
                "layers": 40,
                "tensors": 112,
                "hidden_values": 536870912,
                "token_ids": 65536,
            },
        )
        self.assertEqual(proof["direct_question"]["predictions"], 5)

    def test_prefix_chain(self):
        report = json.loads((ROOT / "chain.json").read_bytes())
        direct = (ROOT / "65536" / "direct.json").read_bytes()
        initial = read(65536, "prefix")
        last = report["extensions"][-1]["end"]
        endpoint = read(last, "query")
        lengths = verify(report, direct, initial, endpoint)
        self.assertEqual(lengths[:2], [98304, 131072])
        self.assertEqual(lengths, list(range(98304, 524289, 32768)))
        self.assertEqual(
            [r["tile"] for r in report["extensions"]],
            [2048] * 2 + [512] * 4 + [256] * 8,
        )
        for row in report["extensions"]:
            if row["end"] in (131072, 262144, 524288):
                result = read(row["end"], "query")
                self.assertEqual(row["checkpoint_sha256"], result["checkpoint_sha256"])
                self.assertEqual(row["prefix_sha256"], result["prefix_sha256"])
        with self.assertRaisesRegex(ValueError, "Unrelated endpoint"):
            verify(report, direct, initial, read(262144, "query"))
        self.assertEqual(report["extensions"][0]["tile"], 2048)
        self.assertEqual(report["extensions"][1]["tile"], 2048)
        for key in (
            "previous_checkpoint",
            "build_hidden_sha256",
            "build_states_sha256",
        ):
            bad = json.loads((ROOT / "chain.json").read_bytes())
            bad["extensions"][1][key] = "f" * 64
            with self.assertRaises(ValueError):
                verify(bad, direct, initial, endpoint)
        report["extensions"][0]["state"][39][0] = "a" * 64
        with self.assertRaises(ValueError):
            verify(report, direct, initial, endpoint)

    def test_published_continuations(self):
        for n, questions, count, first, decode in (
            (65536, 4, 19, 1.33, 4.37),
            (131072, 5, 25, 2.33, 2.36),
            (262144, 6, 28, 1.45, 4.20),
            (524288, 7, 22, 2.20, 2.42),
        ):
            with self.subTest(n=n):
                candidate, ref, proof = [
                    read(n, k) for k in ["query", "reference", "audit"]
                ]
                self.assertEqual(
                    compare_predictions(candidate, ref), proof["continuation"]
                )
                self.assertEqual(proof["continuation"]["prompts"], questions)
                self.assertEqual(proof["continuation"]["predictions"], count)
                archive = proof["archive"]
                self.assertEqual(archive["prefix"], n)
                self.assertEqual(archive["prefix_sha256"], candidate["prefix_sha256"])
                self.assertEqual(
                    archive["checkpoint_sha256"], candidate["checkpoint_sha256"]
                )
                self.assertEqual(archive["kv_bytes"], n * 20480)
                self.assertEqual(archive["pool_bytes"], n * 640)
                self.assertEqual(archive["index_bytes"], n * 2560)
                for size in (
                    candidate["peak_process_bytes"],
                    candidate["peak_resident_bytes"],
                    archive["build_peak_bytes"],
                ):
                    self.assertLess(size, 5_000_000_000)
                    self.assertGreater(size, 0)
                rows = candidate["results"]
                self.assertEqual(len({x["prompt"] for x in rows}), questions)
                self.assertEqual(
                    round(median(x["first_seconds"] for x in rows), 2), first
                )
                self.assertEqual(
                    round(
                        median(
                            x["decode_visible_per_s"]
                            for x in rows
                            if x["visible_tokens"] > 1
                        ),
                        2,
                    ),
                    decode,
                )
                disk = sum(
                    archive[field]
                    for field in (
                        "kv_bytes",
                        "index_bytes",
                        "pool_bytes",
                        "recurrent_bytes",
                        "tape_bytes",
                    )
                )
                correct = sum(x["station_match"] for x in rows)
                matches = proof["continuation"]["predictions"]
                expected = f"| [{n:,}](../runs/qwen4/{n}) | {archive['build_peak_bytes'] / 1e9:.2f} GB | {candidate['peak_process_bytes'] / 1e9:.2f} GB | {disk / 1e9:.2f} GB | {correct}/{questions} | {matches}/{count} | {first:.2f} s | {decode:.2f} tok/s |"
                self.assertIn(
                    expected,
                    (ROOT.parents[1] / "docs/qwen4.md").read_text().splitlines(),
                )
                for row in rows:
                    self.assertEqual(row["answer"].strip("*"), row["expected"])
                    self.assertTrue(row["station_match"])
                    self.assertTrue(row["steps"][-1]["stop"])
                    steps = row["steps"]
                    self.assertAlmostEqual(row["first_seconds"], steps[0]["elapsed"])
                    if len(steps) == 2:
                        self.assertIsNone(row["decode_visible_per_s"])
                    else:
                        elapsed = steps[-2]["elapsed"] - steps[0]["elapsed"]
                        self.assertAlmostEqual(
                            row["decode_visible_per_s"], (len(steps) - 2) / elapsed
                        )
                    for step in steps[1:]:
                        self.assertEqual(step["expert_bytes"], 566231040)
                        self.assertLessEqual(step["kv_bytes"], 41943040)

    def test_states_and_logits_fail_independently(self):
        for name in ("hidden_sha256", "logits_sha256", "token", "offset", "stop"):
            candidate = read(65536, "query")
            step = candidate["results"][2]["steps"][1]
            if name == "stop":
                step[name] = not step[name]
            elif name in ("token", "offset"):
                step[name] += 1
            else:
                step[name] = "f" * 64
            with self.assertRaises(ValueError):
                compare_predictions(candidate, read(65536, "reference"))
        snapshot = read(65536, "prefix")
        snapshot["state"][23][1] = "f" * 64
        with self.assertRaises(ValueError):
            compare_states(snapshot, read(65536, "direct"))

    def test_dropped_prompt_missing_step_and_wrong_checkpoint_fail(self):
        ref = read(131072, "reference")
        for mutate in (
            lambda q: q["results"].pop(),
            lambda q: q["results"][0]["steps"].pop(),
            lambda q: q.update(checkpoint_sha256="0" * 64),
        ):
            candidate = read(131072, "query")
            mutate(candidate)
            with self.assertRaises(ValueError):
                compare_predictions(candidate, ref)


class PublishedChatTest(unittest.TestCase):
    def test_readme_figures_come_from_distinct_512k_runs(self):
        from qwen4_lowram.chat_report import summarize
        from test_benchmark_tables import cells, gb

        n = 524288
        budget = read(n, "cache/budget")
        archive = read(n, "chat/audit")["archive"]
        disk = sum(
            archive[key + "_bytes"]
            for key in ("kv", "index", "pool", "recurrent", "tape")
        )
        sessions = [
            summarize(read(n, "chat/joint/" + name), read(n, "chat/" + ref))
            for name, ref in (
                ("handover", "reference"),
                ("coding", "paired/coding-reference"),
                ("correction", "correction/reference"),
            )
        ]
        peak = max(row["process_gb"] for row in sessions)
        self.assertEqual(
            cells("README.md", f"{n:,} · Native sparse"),
            [gb(budget["resident_bytes"]), f"{peak:.2f} GB", gb(disk) + " on disk"],
        )

        def span(metric):
            values = [r[metric] for r in sessions]
            return f"{min(values):.2f}–{max(values):.2f}"

        text = (ROOT.parents[1] / "README.md").read_text()
        self.assertIn(span("reply_decode_tok_s") + " tokens/s", text)
        evidence, status, _ = cells("README.md", "512K chat")
        matched = sum(r["matched_predictions"] for r in sessions)
        self.assertIn(f"{matched}/{matched}", status)
        self.assertIn(span("median_first_s") + " s", evidence)
        self.assertIn(span("session_output_tok_s") + " tok/s", evidence)
        full, selected = [
            gb(read(n, "cache/" + name)["peak_process_bytes"])
            for name in ("full", "rebuild")
        ]
        self.assertIn(
            f"{full} → {selected}", cells("README.md", "Cache in RAM vs. on disk")[0]
        )
        correct = read(n, "cases/scores")["correct"]
        self.assertIn(
            f"{sum(correct)}/{len(correct)}", cells("README.md", "Factual recall")[0]
        )
