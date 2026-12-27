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


def evidence(obj):
    # Compare every field except clocks, peak memory and the new switch.
    if isinstance(obj, dict):
        return {
            k: evidence(v)
            for k, v in obj.items()
            if not k.endswith(("_s", "_tps"))
            and k not in ("joint_dispatch", "seconds", "peak_bytes")
        }
    if isinstance(obj, list):
        return [evidence(item) for item in obj]
    return obj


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

    def check_reader(self, r, n, size, *, reopened=False):
        self.assertEqual(r["identity"]["tokens"], n)
        pilot = r["pilot"]
        packed = r.get("packed_bytes", n * 28672)
        layer = 1618679108 if n == N else n * 1024
        self.assertEqual(pilot["kv_bytes_read"], 0 if reopened else packed)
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
            self.check_small(n, "joint-small")
            self.check_small(n, "spread")

    def check_small(self, n, kind):
        r, _ = load(f"dynamic/{kind}-{n}.json")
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

    def test_short_requests(self):
        self.check_requests(
            "requests",
            16,
            [19, 1, 9, 19, 17, 14, 16, 20, 37],
            [7, 16, 16, 16, 16, 3, 16, 16, 1],
            98,
            {
                "joint": (4.85, 18.36, 28.52, 15, 665.53, 0.445, 263.38),
                "separate": (4.90, 16.92, 38.68, 23, 1013.57, 0.329, 328.87),
            },
        )

    def test_longer_requests(self):
        self.check_requests(
            "requests32",
            32,
            [19, 1, 6, 17, 27, 28, 22, 10, 51],
            [7, 25, 4, 9, 27, 9, 2, 11, 23],
            102,
            {"overlap": (4.86, 16.01, 31.1, 20, 883.06, 0.393, 297.16)},
        )

    def test_spread_pilot(self):
        profiles = {
            "requests": (4.85, 15.81, 21.33, 13, 578.52, 0.538, 218.03),
            "requests32": (4.85, 16.85, 28.5, 18, 796.05, 0.409, 288.55),
        }
        samples = set()
        saved = 0
        for suite, expected in profiles.items():
            r, _ = load(f"dynamic/{suite}-spread-{N}.json")
            original, _ = load(f"dynamic/{suite}-overlap-{N}.json")
            self.check_reader(r, N, 32768)
            self.assertEqual(r["suite"], suite)
            for k in (
                "identity",
                "reference_sha256",
                "build_sha256",
                "manifest_sha256",
                "packed_bytes",
                "stop_id",
            ):
                self.assertEqual(r[k], original[k])
            pilot = r["pilot"]
            self.assertEqual(
                (pilot["selection"], pilot["queries_per_head"]), ("spread", 24)
            )
            for k in ("prompt_sha256", "sample_sha256"):
                self.assertNotEqual(pilot[k], original["pilot"][k])
            samples.add((pilot["prompt_sha256"], pilot["sample_sha256"]))
            first = r["setup_s"] + r["cases"][0]["first_s"]
            self.assertEqual(round(first, 2), 35.82 if suite == "requests" else 39.26)
            self.assertGreater(
                first, original["setup_s"] + original["cases"][0]["first_s"]
            )
            saved += sum(
                old["kv_bytes_read"] - new["kv_bytes_read"]
                for old, new in zip(original["cases"][1:], r["cases"][1:], strict=True)
            )
            for c, d in zip(r["cases"], original["cases"], strict=True):
                for name in (
                    "prompt",
                    "prompt_tokens",
                    "prompt_sha256",
                    "scores",
                    "tile_rows",
                    "band",
                    "joint_dispatch",
                ):
                    self.assertEqual(c[name], d[name])
            self.assertEqual(self.request_summary(r), expected)
        self.assertEqual(len(samples), 1)
        self.assertEqual(round(saved / 1e9, 2), 174.02)

    def check_requests(self, suite, limit, widths, sizes, visible, runs):
        ref, digest = load(f"dynamic/{suite}-stock-{N}.json")
        anchor, sha = load(f"dynamic/reference-{N}.json")
        self.assertEqual(ref["anchor_sha256"], sha)
        self.assertEqual(ref["method"], "stock_independent_active_suffixes")
        self.assertEqual((ref["steps"], ref["stop_id"]), (limit, 151643))
        cases = ref["cases"]
        self.assertEqual([c["prompt_tokens"] for c in cases], widths)
        self.assertEqual(cases[0]["scores"], anchor["scores"][:7])
        self.assertEqual(cases[0]["prompt_sha256"], anchor["prompt_sha256"])
        prompts = [c["prompt_sha256"] for c in cases]
        self.assertEqual(len(set(prompts)), 9)
        earlier = ["extended"]
        if suite == "requests32":
            self.assertEqual(
                digest,
                "263b9544a94d2454ff3aa9a55c1871c12f2f98ce438076b028aa973be5ee5907",
            )
            earlier.extend(["requests-stock", "continuations"])
        for previous in earlier:
            old, _ = load(f"dynamic/{previous}-{N}.json")
            self.assertFalse(
                set(prompts[1:]) & {c["prompt_sha256"] for c in old["cases"]}
            )
        self.assertEqual([len(c["scores"]) for c in cases], sizes)
        self.assertEqual(ref["elapsed_s"], sorted(set(ref["elapsed_s"])))
        self.assertEqual(len(ref["elapsed_s"]), max(sizes))
        self.assertEqual(
            ref["active"],
            [[j for j, n in enumerate(sizes) if n > i] for i in range(max(sizes))],
        )
        self.assertEqual(ref["packed_read"], ref["packed_bytes"] * max(sizes))
        self.assertEqual(ref["decoded_bytes"], N * max(sizes) * 28672)
        for i, c in enumerate(cases):
            self.assertEqual(c["prompt"], i)
            for j, score in enumerate(c["scores"]):
                for h in ("logits_sha256", "hidden_sha256"):
                    self.assertEqual(len(bytes.fromhex(score[h])), 32)
                self.assertEqual(score["token"] == 151643, j + 1 == sizes[i] < limit)
                self.assertEqual(score["logits_elements"], 151936)
                self.assertEqual(
                    score["hidden_elements"],
                    1536 * (c["prompt_tokens"] if not j else 1),
                )
        for kind, expected in runs.items():
            r, _ = load(f"dynamic/{suite}-{kind}-{N}.json")
            self.assertEqual((r["suite"], r["stop_id"]), (suite, 151643))
            self.assertEqual(r["reference_sha256"], digest)
            for k in ("identity", "packed_bytes", "manifest_sha256", "build_sha256"):
                self.assertEqual(r[k], ref[k])
                self.assertEqual(r[k], anchor[k])
            if kind == "overlap":
                self.check_reader(r, N, 32768)
                self.assertTrue(
                    all(c["joint_dispatch"] == "overlap" for c in r["cases"])
                )
                self.assertEqual(round(volume(r) / 1e9, 2), 1016.81)
            if kind == "joint":
                self.check_reader(r, N, 32768)
                self.assertEqual(round(volume(r) / 1e9, 2), 799.28)
                self.assertEqual(round(duration(r), 2), 263.38)
            for c, d in zip(r["cases"], cases, strict=True):
                for k in ("prompt_sha256", "prompt_tokens", "prompt", "scores"):
                    self.assertEqual(c[k], d[k])
                self.assertEqual((c["width"], c["fan"], c["temperature"]), (16, 2, 0.1))
                self.assertEqual(c["draft_rows_per_head"], [65536, 32768])
                self.assertEqual((c["band"], c["tile_rows"]), (16384, 65536))
                self.assertEqual(
                    c["kv_bytes_read"],
                    r["packed_bytes"]
                    + len(c["rounds"]) * (r["packed_bytes"] - 1618679108),
                )
            self.assertEqual(
                sum(s["token"] != 151643 for c in r["cases"][1:] for s in c["scores"]),
                visible,
            )
            self.assertEqual(self.request_summary(r), expected)

    @staticmethod
    def request_summary(r):
        new = r["cases"][1:]
        texts = sum(s["token"] != 151643 for c in new for s in c["scores"])
        seconds = sum(c["total_s"] + c.get("reset_s", 0) for c in new)
        return (
            round(r["peak_bytes"] / 1e9, 2),
            round(median(c["first_s"] for c in new), 2),
            round(median(c["total_s"] for c in new), 2),
            sum(1 + len(c["rounds"]) for c in new),
            round(sum(c["kv_bytes_read"] for c in new) / 1e9, 2),
            round(texts / seconds, 3),
            round(duration(r), 2),
        )

    def test_overlap_preserves_trees_scores_and_reads(self):
        old, _ = load(f"dynamic/requests-joint-{N}.json")
        r, _ = load(f"dynamic/requests-overlap-{N}.json")
        self.check_reader(r, N, 32768)
        self.assertEqual(evidence(old), evidence(r))
        for c in r["cases"]:
            self.assertEqual(c["joint_dispatch"], "overlap")
        fresh = r["cases"][1:]
        seconds = sum(c["total_s"] + c["reset_s"] for c in fresh)
        self.assertEqual(round(r["peak_bytes"] / 1e9, 2), 4.85)
        self.assertEqual(round(98 / seconds, 3), 0.473)
        self.assertEqual(round(median(c["first_s"] for c in fresh), 2), 17.18)
        self.assertEqual(round(median(c["total_s"] for c in fresh), 2), 27.26)
        self.assertEqual(round(r["setup_s"] + r["cases"][0]["first_s"], 2), 27.16)
        self.assertEqual(round(duration(r), 2), 242.50)

    def test_reused_pilot_matches_fresh_selection(self):
        original, _ = load(f"dynamic/requests-overlap-{N}.json")
        created, _ = load(f"dynamic/pilot-save-{N}.json")
        restored, _ = load(f"dynamic/requests-reopen-{N}.json")
        stock, sha = load(f"dynamic/reference-{N}.json")
        self.check_reader(created, N, 32768)
        self.check_reader(restored, N, 32768, reopened=True)
        self.assertEqual(created["suite"], "code")
        self.assertEqual(created["reference_sha256"], sha)
        self.assertEqual(created["cases"][0]["scores"], stock["scores"])
        self.assertEqual(created["cases"][0]["prompt_sha256"], stock["prompt_sha256"])
        for field in ("identity", "manifest_sha256", "build_sha256", "packed_bytes"):
            self.assertEqual(created[field], stock[field])
        start = created["pilot"]
        reopened = restored["pilot"]
        self.assertEqual((start["bank_mode"], reopened["bank_mode"]), ("write", "read"))
        self.assertEqual(len(bytes.fromhex(start["bank_sha256"])), 32)
        self.assertEqual(start["bank_bytes"], 1158685494)
        for field in ("bank_sha256", "bank_bytes", "prompt_sha256", "sample_sha256"):
            self.assertEqual(start[field], reopened[field])
        # Everything except the pilot's I/O, timings and footprint must match
        # the fresh run, including all scores after rejections and live rows.
        a, b = evidence(original), evidence(restored)
        self.assertEqual(
            a.pop("pilot"),
            {k: v for k, v in b.pop("pilot").items() if not k.startswith("bank_")}
            | {"kv_bytes_read": original["packed_bytes"]},
        )
        self.assertEqual(a, b)
        self.assertEqual(volume(original) - volume(restored), original["packed_bytes"])
        self.assertEqual(
            round((volume(restored) + reopened["bank_bytes"]) / 1e9, 2), 755.32
        )
        self.assertEqual(
            round(restored["setup_s"] + restored["cases"][0]["first_s"], 2), 24.06
        )
        self.assertEqual(round(duration(restored), 2), 247.42)
        self.assertEqual(round(restored["peak_bytes"] / 1e9, 2), 4.84)
