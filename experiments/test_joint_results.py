"""Reconcile exact prompt trees, refreshes and cold-start costs without MLX."""

import unittest
from statistics import median

from test_priority_results import STEPS, N, load


def duration(report):
    return report["setup_s"] + sum(
        c["total_s"] + c.get("reset_s", 0) for c in report["cases"]
    )


def volume(report):
    return report.get("pilot", {}).get("kv_bytes_read", 0) + sum(
        c["kv_bytes_read"] for c in report["cases"]
    )


class JointEvidence(unittest.TestCase):
    def walk(self, scores, start, row, width, stop):
        # The initial tree has an implicit prompt root. Fallback rounds
        # include the last committed token as their explicit root.
        nodes = row["nodes"]
        self.assertLessEqual(len(nodes), width)
        if start:
            self.assertEqual(nodes[0], [-1, scores[start - 1]["token"]])
            nodes = nodes[1:]
        edges = {}
        for i, (parent, token) in enumerate(nodes, 1):
            self.assertTrue(0 <= parent < i)
            self.assertTrue(0 <= token < 151936)
            self.assertNotEqual(token, stop)
            self.assertNotIn((parent, token), edges)
            edges[parent, token] = i
        cursor, j = 0, start
        while True:
            self.assertLess(j, len(scores))
            nxt = edges.get((cursor, scores[j]["token"]))
            j += 1
            if nxt is None:
                break
            cursor = nxt
        self.assertEqual((row["chosen"], row["released"]), (cursor, j - start))
        return j

    def check_reader(self, r, n, size):
        self.assertEqual(r["identity"]["tokens"], n)
        pilot = r["pilot"]
        packed = r.get("packed_bytes", n * 28672)
        layer = 1618679108 if n == N else n * 1024
        self.assertEqual(pilot["kv_bytes_read"], packed)
        self.assertTrue(0 < pilot["seconds"] < r["setup_s"])
        self.assertEqual(pilot["tokens"], 24)
        self.assertEqual(len(bytes.fromhex(pilot["prompt_sha256"])), 32)
        self.assertEqual(len(bytes.fromhex(pilot["sample_sha256"])), 32)
        if n == N:
            self.assertEqual(r["checked_bytes"], packed)
            self.assertEqual(r["checked_during_prompt"], 1792)
        self.assertLess(r["peak_bytes"], 5e9 if size == 32768 else 7e9)
        for i, c in enumerate(r["cases"]):
            self.assertEqual(
                (c["tokens"], c["prompt"], c["method"]), (n, i, "joint_prompt")
            )
            self.assertEqual(c["sample_sha256"], pilot["sample_sha256"])
            self.assertEqual((c["width"], c["fan"], c["temperature"]), (16, 2, 0.1))
            self.assertEqual(c["draft_rows_per_head"], [2 * size, size])
            self.assertEqual(c["first_layer_words"], 512 * n)
            count = len(c["rounds"])
            self.assertEqual(c["kv_bytes_read"], packed + count * (packed - layer))
            self.assertEqual(c["decoded_bytes"], (28 + count * 27) * n * 1024)
            table = c["table_verification"]
            self.assertEqual(table["bytes_per_round_saved"], layer)
            self.assertEqual(len(table["reused_per_round"]), count)
            scores = c["scores"]
            first = c["initial"]
            stop = r.get("stop_id")
            sent = self.walk(scores, 0, first, c["width"], stop)
            t = c["first_s"]
            self.assertTrue(0 < first["draft_s"] + first["verify_s"] <= t)
            self.assertGreater(c["reset_s"], 0)
            updates = [first["refresh"], *c["refresh"]]
            self.assertEqual(len(updates), 1 + count)
            used = 0
            for u in updates:
                self.assertEqual(len(bytes.fromhex(u["positions_sha256"])), 32)
                self.assertTrue(0 <= u["outside_base"] <= u["selected"])
            for j, row in enumerate(c["rounds"]):
                sent = self.walk(scores, sent, row, c["width"], stop)
                if row.get("forecasts", len(row["nodes"]) - 1):
                    used += updates[j]["outside_base"]
                self.assertGreater(row["emitted_s"], t)
                t = row["emitted_s"]
            self.assertEqual(c["fresh_rows_used"], used)
            self.assertEqual(sent, len(scores))
            self.assertLessEqual(t, c["total_s"])
            self.assertAlmostEqual(c["end_to_end_tps"], sent / c["total_s"])
            if count:
                self.assertAlmostEqual(
                    c["decode_tps"],
                    (sent - first["released"]) / (c["total_s"] - c["first_s"]),
                )
            else:
                self.assertIsNone(c["decode_tps"])

    def test_stock_anchors(self):
        for n in (65536, 130560):
            r, _ = load(f"dynamic/joint-small-{n}.json")
            self.check_reader(r, n, 32768)
            stock, digest = load(f"reader/parity-stock-{n}.json")
            self.assertEqual(r["reference_sha256"], digest)
            self.assertEqual(r["manifest_sha256"], stock["manifest_sha256"])
            self.assertEqual(r["identity"]["input_sha256"], stock["input_sha256"])
            (c,) = r["cases"]
            self.assertEqual([s["token"] for s in c["scores"]], stock["ids"][:STEPS])
            self.assertEqual(
                [s["logits_sha256"] for s in c["scores"]], stock["logits"][:STEPS]
            )

    def test_frozen_stops(self):
        base, _ = load(f"dynamic/eos-{N}.json")
        control, digest = load(f"dynamic/extended-{N}.json")
        self.assertEqual(round(duration(base), 2), 117.14)
        self.assertEqual(round(volume(base) / 1e9, 2), 398.02)
        for name, size, first, med, total in (
            ("joint", 65536, [5, 3, 9, 2], 19.29, 92.54),
            ("joint-small", 32768, [1, 3, 9, 2], 20.70, 105.74),
        ):
            r, _ = load(f"dynamic/{name}-{N}.json")
            self.check_reader(r, N, size)
            for k in ("identity", "manifest_sha256", "packed_bytes", "build_sha256"):
                self.assertEqual(r[k], control[k])
            self.assertEqual(r["reference_sha256"], digest)
            self.assertEqual(r["stop_id"], 151643)
            for c, b, f, target in zip(
                r["cases"], base["cases"], first, control["cases"], strict=True
            ):
                self.assertEqual(c["prompt_sha256"], target["prompt_sha256"])
                self.assertEqual(c["prompt_tokens"], target["prompt_tokens"])
                stop = next(
                    i + 1
                    for i, s in enumerate(target["scores"])
                    if s["token"] == 151643
                )
                self.assertEqual(c["scores"], target["scores"][:stop])
                self.assertEqual(c["scores"], b["scores"])
                self.assertEqual(c["initial"]["released"], f)
                self.assertEqual(len(c["rounds"]), int(f < stop))
            self.assertEqual(round(volume(r) / 1e9, 2), 312.63)
            self.assertEqual(round(duration(r), 2), total)
            self.assertEqual(round(median(c["total_s"] for c in r["cases"]), 2), med)
            self.assertGreater(
                r["setup_s"] + r["cases"][0]["first_s"],
                base["setup_s"] + base["cases"][0]["first_s"],
            )
