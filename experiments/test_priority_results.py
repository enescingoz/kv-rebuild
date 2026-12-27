"""Reconcile every released path, logit, reference and logical read without MLX."""

import json
import unittest
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from statistics import median

RUNS = Path(__file__).resolve().parents[1] / "runs"
N = 2097152
STEPS = 32


def load(name):
    data = (RUNS / name).read_bytes()
    return json.loads(data), sha256(data).hexdigest()


class VerifiedPaths(unittest.TestCase):
    def test_reference(self):
        r, digest = load(f"dynamic/continuations-{N}.json")
        self.assertEqual(
            digest, "336ff16f806efabaa6a1675096a00c7f6e99c3290aacf7da6bee0dc61c77dced"
        )
        audit, audit_sha = load(f"research/audit-{N}.json")
        baseline, _ = load(f"dynamic/reference-{N}.json")
        for key in ("build_sha256", "identity", "manifest_sha256", "packed_bytes"):
            self.assertEqual(r[key], baseline[key])
        self.assertEqual(r["method"], "stock_independent_suffixes")
        self.assertEqual(r["audit_sha256"], audit_sha)
        self.assertEqual(r["packed_read"], STEPS * r["packed_bytes"])
        self.assertEqual(r["decoded_bytes"], STEPS * N * 28672)
        self.assertEqual(len(r["elapsed_s"]), STEPS)
        self.assertEqual(r["elapsed_s"], sorted(set(r["elapsed_s"])))
        self.assertEqual([c["prompt_tokens"] for c in r["cases"]], [13, 12, 9, 16])
        for i, c in enumerate(r["cases"]):
            self.assertEqual(c["prompt"], i)
            self.assertEqual(len(c["scores"]), STEPS)
            if i < 3:
                self.assertEqual(c["scores"][:4], audit["branches"][i]["scores"])
            for j, s in enumerate(c["scores"]):
                self.assertEqual(s["logits_elements"], 151936)
                self.assertEqual(
                    s["hidden_elements"], 1536 * (c["prompt_tokens"] if j == 0 else 1)
                )
                for key in ("logits_sha256", "hidden_sha256"):
                    self.assertEqual(len(bytes.fromhex(s[key])), 32)

    def check_path(
        self, case, packed, method="priority_tree", *, steps=STEPS, table_bytes=0
    ):
        n = case["tokens"]
        scores = case["scores"]
        self.assertEqual(len(scores), steps)
        self.assertEqual(case["method"], method)
        self.assertEqual(len(bytes.fromhex(case["sample_sha256"])), 32)
        scans = len(case["rounds"]) + 1
        saved = 0
        if table_bytes:
            first = case["table_verification"]
            self.assertEqual(first["bytes_per_round_saved"], table_bytes)
            self.assertEqual(case["first_layer_words"], n * 512)
            counts = first["reused_per_round"]
            self.assertEqual(len(counts), scans - 1)
            for row, hits in zip(case["rounds"], counts, strict=True):
                self.assertLessEqual(hits, row.get("forecasts", len(row["nodes"]) - 1))
                self.assertGreaterEqual(hits, 0)
            self.assertGreater(sum(counts), 0)
            saved = n * 1024 * (scans - 1)
        else:
            self.assertNotIn("table_verification", case)
        self.assertEqual(
            case["kv_bytes_read"], packed * scans - table_bytes * (scans - 1)
        )
        self.assertEqual(case["decoded_bytes"], 28672 * n * scans - saved)
        self.assertAlmostEqual(
            case["decode_tps"], (steps - 1) / (case["total_s"] - case["first_s"])
        )
        self.assertAlmostEqual(case["end_to_end_tps"], steps / case["total_s"])
        self.assertGreater(case["first_s"], 0)
        t = case["first_s"]
        offset = 1
        for row in case["rounds"]:
            nodes = row["nodes"]
            self.assertTrue(1 <= len(nodes) <= case["width"])
            self.assertEqual(nodes[0], [-1, scores[offset - 1]["token"]])
            self.assertEqual(len(nodes), len(set(map(tuple, nodes))))
            for i, (parent, token) in enumerate(nodes[1:], 1):
                self.assertTrue(0 <= parent < i)
                self.assertTrue(0 <= token < 151936)
            edges = {tuple(item): i for i, item in enumerate(nodes)}
            current = 0
            start = offset
            while True:
                nxt = edges.get((current, scores[offset]["token"]))
                offset += 1
                if nxt is None:
                    break
                current = nxt
            self.assertEqual(row["chosen"], current)
            self.assertEqual(row["released"], offset - start)
            duration = sum(row[key] for key in ("prime_s", "draft_s", "verify_s"))
            self.assertTrue(0 < duration <= row["emitted_s"] - t + 1e-6)
            t = row["emitted_s"]
        self.assertEqual(offset, steps)
        self.assertLessEqual(t, case["total_s"])

    def test_code_matches(self):
        for n in (65536, 130560, N):
            casefile, _ = load(f"dynamic/priority-{n}.json")
            (case,) = casefile["cases"]
            self.assertEqual(casefile["suite"], "code")
            self.assertEqual(casefile["identity"]["tokens"], n)
            self.assertEqual(case["tokens"], n)
            self.check_path(case, casefile.get("packed_bytes", n * 28672))
            if n == N:
                ref, sha = load(f"dynamic/reference-{n}.json")
                for key in ("identity", "build_sha256", "packed_bytes"):
                    self.assertEqual(casefile[key], ref[key])
                self.assertEqual(case["scores"], ref["scores"])
                self.assertEqual(case["prompt_sha256"], ref["prompt_sha256"])
            else:
                ref, sha = load(f"reader/parity-stock-{n}.json")
                self.assertEqual(
                    ref["input_sha256"], casefile["identity"]["input_sha256"]
                )
                self.assertEqual(
                    [s["token"] for s in case["scores"]], ref["ids"][:STEPS]
                )
                self.assertEqual(
                    [s["logits_sha256"] for s in case["scores"]], ref["logits"][:STEPS]
                )
            self.assertEqual(casefile["reference_sha256"], sha)
            self.assertEqual(casefile["manifest_sha256"], ref["manifest_sha256"])

    def test_pilot_matches_reproduction(self):
        pilot, _ = load(f"dynamic/priority-pilot-{N}.json")
        report, _ = load(f"dynamic/priority-{N}.json")
        case = report["cases"][0]
        self.assertEqual(case["scores"], pilot["scores"])
        self.assertEqual(case["sample_sha256"], pilot["signature"])
        self.assertEqual(pilot["packed"], case["kv_bytes_read"])
        self.assertEqual(pilot["read"], case["decoded_bytes"])
        self.assertEqual(round(pilot["packed"] / STEPS / 1e9, 2), 11.28)
        self.assertEqual(round(pilot["peak"] / 1e9, 2), 6.67)
        self.assertEqual(round(pilot["decode_tps"], 3), 0.497)
        self.assertEqual(round(case["decode_tps"], 3), 0.329)
        self.assertAlmostEqual(
            pilot["decode_tps"], 31 / (pilot["total_s"] - pilot["first_s"])
        )
        for a, b in zip(pilot["rounds"], case["rounds"], strict=True):
            self.assertEqual([[p, v[0]] for p, v in a["nodes"]], b["nodes"])
            self.assertEqual(a["chosen"], b["chosen"])
            self.assertEqual(a["taken"], b["released"])

    def test_boundary_prompts(self):
        ref, sha = load(f"dynamic/continuations-{N}.json")
        report, _ = load(f"dynamic/priority-boundary-{N}.json")
        self.assertEqual(report["suite"], "boundary")
        self.assertEqual(report["reference_sha256"], sha)
        for key in ("identity", "build_sha256", "packed_bytes", "manifest_sha256"):
            self.assertEqual(report[key], ref[key])
        for case, target in zip(report["cases"], ref["cases"], strict=True):
            self.assertEqual(case["tokens"], N)
            self.check_path(case, report["packed_bytes"])
            for key in ("scores", "prompt", "prompt_sha256", "prompt_tokens"):
                self.assertEqual(case[key], target[key])

    def test_segment_readers(self):
        for suffix in ("65536", "130560", "2097152", "boundary-2097152"):
            old, _ = load(f"dynamic/priority-{suffix}.json")
            new, _ = load(f"dynamic/segments-{suffix}.json")
            for key in ("identity", "manifest_sha256", "reference_sha256", "suite"):
                self.assertEqual(old[key], new[key])
            n = new["identity"]["tokens"]
            if n == N:
                self.assertEqual(old["packed_bytes"], new["packed_bytes"])
                self.assertEqual(old["build_sha256"], new["build_sha256"])
            for baseline, case in zip(old["cases"], new["cases"], strict=True):
                self.check_path(
                    case, new.get("packed_bytes", n * 28672), "segment_tree"
                )
                for key in (
                    "scores",
                    "prompt",
                    "prompt_tokens",
                    "prompt_sha256",
                    "sample_sha256",
                    "tokens",
                ):
                    self.assertEqual(baseline[key], case[key])
                self.assertEqual(
                    (case["width"], case["fan"], case["temperature"]), (16, 2, 0.1)
                )
                self.assertEqual(case["buffers"], 3)
                self.assertTrue(0 <= case["read_wait_s"] <= case["total_s"])
                self.assertEqual(case["first_layer_words"], n * 512)
                self.assertEqual(
                    case["table_bytes"], 4 * n + 1024 * case["dictionary_entries"] + 4
                )
                if n == N:
                    self.assertEqual(case["dictionary_entries"], 21161)
                    self.assertEqual(case["table_bytes"], 30057476)
                    if new["suite"] == "code":
                        self.assertEqual(len(case["rounds"]), 4)
                        self.assertEqual(
                            round(case["kv_bytes_read"] / 1e9 / STEPS, 2), 7.05
                        )
                        self.assertEqual(round(new["peak_bytes"] / 1e9, 2), 4.88)

            if new["suite"] == "boundary":
                cases = new["cases"]
                self.assertEqual([1 + len(c["rounds"]) for c in cases], [7, 8, 4, 5])
                self.assertEqual(round(new["peak_bytes"] / 1e9, 2), 5.26)
                self.assertEqual(
                    round(median(c["decode_tps"] for c in cases), 3), 0.414
                )
                self.assertEqual(round(median(c["first_s"] for c in cases), 2), 33.68)

    def test_million_token_continuation(self):
        n = 1_048_576
        ref, sha = load(f"dynamic/reference-{n}.json")
        build, built = load(f"research/seg-{n}.json")
        baseline, _ = load(f"dynamic/reference-{N}.json")
        self.assertEqual(
            sha, "63ae934fdd508bd6fd86d74dff1d6c016036f6ed46815d1950bbc683ba7c1790"
        )
        for key in ("identity", "manifest_sha256", "packed_bytes"):
            self.assertEqual(ref[key], build[key])
        self.assertEqual(ref["build_sha256"], built)
        self.assertEqual(ref["method"], "stock_two_head")
        self.assertEqual(ref["packed_read"], STEPS * ref["packed_bytes"])
        self.assertEqual(ref["decoded_bytes"], STEPS * n * 28672)
        self.assertEqual(len(ref["elapsed_s"]), STEPS)
        self.assertEqual(ref["elapsed_s"], sorted(set(ref["elapsed_s"])))
        for key in ("prompt_sha256", "prompt_tokens"):
            self.assertEqual(ref[key], baseline[key])
        report, _ = load(f"dynamic/tiled-{n}.json")
        self.assertEqual(report["reference_sha256"], sha)
        for key in ("identity", "manifest_sha256", "packed_bytes", "build_sha256"):
            self.assertEqual(report[key], ref[key])
        (case,) = report["cases"]
        self.assertEqual(case["tokens"], n)
        self.check_path(case, ref["packed_bytes"], "tiled_tree")
        for key in ("prompt_sha256", "prompt_tokens", "scores"):
            self.assertEqual(case[key], ref[key])

    def test_tiled_readers(self):
        for suffix in ("65536", "130560", "2097152", "boundary-2097152"):
            prior, _ = load(f"dynamic/segments-{suffix}.json")
            new, _ = load(f"dynamic/tiled-{suffix}.json")
            for key in ("identity", "manifest_sha256", "reference_sha256", "suite"):
                self.assertEqual(new[key], prior[key])
            n = prior["identity"]["tokens"]
            if n == N:
                for key in ("build_sha256", "packed_bytes"):
                    self.assertEqual(new[key], prior[key])
            for case, old in zip(new["cases"], prior["cases"], strict=True):
                self.check_path(case, new.get("packed_bytes", n * 28672), "tiled_tree")
                for key in (
                    "tokens",
                    "prompt",
                    "prompt_tokens",
                    "prompt_sha256",
                    "scores",
                    "sample_sha256",
                    "width",
                    "fan",
                    "temperature",
                    "buffers",
                    "dictionary_entries",
                    "first_layer_words",
                    "table_bytes",
                    "kv_bytes_read",
                ):
                    self.assertEqual(case[key], old[key])
                self.assertEqual(case["tile_rows"], 16384)
                self.assertTrue(case["lazy_weights"])
                for a, b in zip(case["rounds"], old["rounds"], strict=True):
                    self.assertEqual(a["nodes"], b["nodes"])
                    self.assertEqual(a["chosen"], b["chosen"])
                    self.assertEqual(a["released"], b["released"])

    def test_tiled_pilots(self):
        for key in ("2097152", "boundary-2097152"):
            pilot, _ = load(f"dynamic/tiled-pilot-{key}.json")
            run, _ = load(f"dynamic/tiled-{key}.json")
            for field in (
                "identity",
                "build_sha256",
                "reference_sha256",
                "manifest_sha256",
                "packed_bytes",
            ):
                self.assertEqual(pilot[field], run[field])
            for orig, case in zip(pilot["cases"], run["cases"], strict=True):
                # The pilot used the earlier segment report format. Its
                # memory diagnostics ran inside the timing interval.
                self.check_path(orig, pilot["packed_bytes"], "segment_tree")
                for field in (
                    "scores",
                    "prompt_sha256",
                    "sample_sha256",
                    "kv_bytes_read",
                ):
                    self.assertEqual(orig[field], case[field])
                self.assertEqual(
                    [r["nodes"] for r in orig["rounds"]],
                    [r["nodes"] for r in case["rounds"]],
                )
            for report in (pilot, run):
                self.assertLess(report["peak_bytes"], 5_000_000_000)
            if key == "2097152":
                self.assertEqual(round(pilot["cases"][0]["decode_tps"], 3), 0.919)
                self.assertEqual(round(run["cases"][0]["decode_tps"], 3), 0.627)
            else:
                self.assertEqual(
                    round(median(c["decode_tps"] for c in pilot["cases"]), 3), 0.471
                )

    def test_prompt_pipeline(self):
        for suffix in ("65536", "130560", "1048576", "2097152", "repeat-2097152"):
            n = int(suffix.split("-")[-1])
            report, _ = load(f"dynamic/pipeline-{suffix}.json")
            control, _ = load(f"dynamic/tiled-{n}.json")
            for key in ("identity", "manifest_sha256", "reference_sha256", "suite"):
                self.assertEqual(report[key], control[key])
            (case,) = report["cases"]
            (baseline,) = control["cases"]
            for key in (
                "scores",
                "sample_sha256",
                "prompt_sha256",
                "prompt_tokens",
                "tokens",
                "first_layer_words",
                "tile_rows",
                "kv_bytes_read",
                "decoded_bytes",
            ):
                self.assertEqual(case[key], baseline[key])
            self.assertEqual(case["prompt_buffers"], 2)
            self.check_path(
                case, report.get("packed_bytes", n * 28672), "pipeline_tree"
            )
            self.assertEqual(
                [a["nodes"] for a in case["rounds"]],
                [a["nodes"] for a in baseline["rounds"]],
            )
            if n >= 1048576:
                self.assertEqual(report["build_sha256"], control["build_sha256"])
                self.assertEqual(report["checked_bytes"], control["packed_bytes"])
                self.assertEqual(report["checked_during_prompt"], n // 131072 * 28 * 4)
                self.assertEqual(
                    report["checked_bytes"] * (len(case["rounds"]) + 1),
                    case["kv_bytes_read"],
                )
            else:
                self.assertNotIn("checked_during_prompt", report)
            if n == N:
                self.assertEqual(case["first_layer_words"], 1_073_741_824)
                self.assertEqual(report["checked_bytes"], 45_124_044_308)
                if suffix.isdigit():
                    self.assertEqual(
                        round(report["setup_s"] + case["first_s"], 2), 29.28
                    )
                    self.assertEqual(
                        round(control["setup_s"] + baseline["first_s"], 2), 55.56
                    )
                    self.assertEqual(round(case["decode_tps"], 3), 0.642)

    def check_live(
        self,
        case,
        baseline,
        packed,
        band=4096,
        rows=65536,
        *,
        steps=STEPS,
        table_bytes=0,
        tile_rows=16384,
    ):
        self.check_path(
            case,
            packed,
            "live_tree" if band else "large_tree",
            steps=steps,
            table_bytes=table_bytes,
        )
        for key in ("prompt_sha256", "prompt_tokens", "tokens", "scores"):
            self.assertEqual(case[key], baseline[key])
        self.assertEqual(case["tile_rows"], tile_rows)
        self.assertEqual(case["prompt_buffers"], 2)
        self.assertEqual(case["draft_rows_per_head"], [2 * rows, rows])
        self.assertEqual(case["band"], band)
        n = case["tokens"]
        history = case["refresh"]
        self.assertEqual(len(history), len(case["rounds"]) if band else 0)
        self.assertEqual(
            case["fresh_rows_used"],
            sum(
                row["outside_base"]
                for i, row in enumerate(history[:-1])
                if case["rounds"][i + 1].get(
                    "forecasts", len(case["rounds"][i + 1]["nodes"]) - 1
                )
                > 0
            ),
        )
        if not band:
            return
        layers = 7 * int(n > 2 * rows) + 20 * int(n > rows)
        for row in history:
            self.assertEqual(row["layers"], layers)
            self.assertEqual(row["selected"], 2 * layers * ((n + band - 1) // band))
            self.assertTrue(0 <= row["outside_base"] <= row["selected"])
            self.assertEqual(len(bytes.fromhex(row["positions_sha256"])), 32)
        if layers and len(history) > 1:
            self.assertGreater(case["fresh_rows_used"], 0)
            self.assertGreater(len({row["positions_sha256"] for row in history}), 1)

    def test_wide_live(self):
        for n in (65536, 130560, N):
            baseline, _ = load(f"dynamic/pipeline-{n}.json")
            report, _ = load(f"dynamic/live-{n}.json")
            for key in ("manifest_sha256", "identity", "reference_sha256", "suite"):
                self.assertEqual(report[key], baseline[key])
            case = report["cases"][0]
            self.check_live(
                case, baseline["cases"][0], report.get("packed_bytes", n * 28672)
            )
            self.assertEqual(
                (case["width"], case["fan"], case["temperature"]), (20, 2, 0.1)
            )
            if n == N:
                self.assertEqual(case["fresh_rows_used"], 45084)
                self.assertEqual(len(case["rounds"]), 3)
                self.assertEqual(round(report["peak_bytes"] / 1e9, 2), 6.08)
                self.assertEqual(round(case["decode_tps"], 3), 0.751)

    def test_refresh_changes_following_tree_only(self):
        fixed, _ = load(f"dynamic/large-{N}.json")
        live, _ = load(f"dynamic/live-{N}.json")
        pilot, _ = load(f"dynamic/large-pilot-{N}.json")
        for key in (
            "manifest_sha256",
            "identity",
            "reference_sha256",
            "build_sha256",
            "checked_bytes",
            "checked_during_prompt",
        ):
            self.assertEqual(fixed[key], live[key])
            self.assertEqual(fixed[key], pilot[key])
        a, b, c = (a["cases"][0] for a in (fixed, live, pilot))
        self.check_live(a, b, fixed["packed_bytes"], 0)
        self.check_path(c, pilot["packed_bytes"], "pipeline_tree")
        self.assertEqual(a["scores"], c["scores"])
        for key in ("width", "fan", "temperature", "sample_sha256"):
            self.assertEqual(a[key], b[key])
            self.assertEqual(a[key], c[key])

        def tree(case):
            return [r["nodes"] for r in case["rounds"]]

        self.assertEqual(tree(a), tree(c))
        self.assertEqual(tree(a)[0], tree(b)[0])
        self.assertNotEqual(tree(a)[1], tree(b)[1])
        self.assertEqual(len(tree(a)), 2)
        self.assertEqual(round(a["kv_bytes_read"] / 1e9 / STEPS, 2), 4.23)
        self.assertEqual(round(a["decode_tps"], 3), 0.924)
        self.assertEqual(round(c["decode_tps"], 3), 1.057)

    def test_live_continuations(self):
        x, _ = load(f"dynamic/live-boundary-{N}.json")
        prior, _ = load(f"dynamic/tiled-boundary-{N}.json")
        self.assertEqual(x["suite"], "boundary")
        for key in (
            "identity",
            "manifest_sha256",
            "build_sha256",
            "reference_sha256",
            "packed_bytes",
        ):
            self.assertEqual(x[key], prior[key])
        self.assertEqual(len(x["cases"]), 4)
        for case, orig in zip(x["cases"], prior["cases"], strict=True):
            self.check_live(case, orig, x["packed_bytes"])
        self.assertEqual(
            round(median(case["decode_tps"] for case in x["cases"]), 3), 0.427
        )
        self.assertEqual(round(x["peak_bytes"] / 1e9, 2), 6.14)

    def test_live_width_and_prefix_controls(self):
        for suffix, n, width, speed in (
            ("1048576", 1_048_576, 20, 1.072),
            ("24-2097152", N, 24, 0.568),
        ):
            d, _ = load(f"dynamic/live-{suffix}.json")
            ref, _ = load(f"dynamic/pipeline-{n}.json")
            for key in (
                "manifest_sha256",
                "build_sha256",
                "identity",
                "reference_sha256",
                "packed_bytes",
                "checked_bytes",
                "checked_during_prompt",
            ):
                self.assertEqual(d[key], ref[key])
            (case,) = d["cases"]
            self.check_live(case, ref["cases"][0], d["packed_bytes"])
            self.assertEqual(case["width"], width)
            self.assertEqual(round(case["decode_tps"], 3), speed)
            self.assertEqual(len(case["rounds"]), 3)
            self.assertLess(d["peak_bytes"], 7_000_000_000)
            if n == N:
                base, _ = load(f"dynamic/live-{N}.json")
                short = base["cases"][0]
                self.assertEqual(case["sample_sha256"], short["sample_sha256"])
                self.assertEqual(
                    case["rounds"][0]["nodes"][:20], short["rounds"][0]["nodes"]
                )
                self.assertEqual(case["refresh"][0], short["refresh"][0])

    def test_batched_draft_ranking(self):
        for size, width, prefix, rows in (
            (65536, 16, "rank", 32768),
            (130560, 16, "rank", 32768),
            (N, 16, "rank", 32768),
            (N, 20, "rank-wide", 65536),
        ):
            d, _ = load(f"dynamic/{prefix}-{size}.json")
            ref, _ = load(f"dynamic/live-{size}.json")
            for key in ("suite", "manifest_sha256", "reference_sha256", "identity"):
                self.assertEqual(d[key], ref[key])
            self.assertLess(
                d["peak_bytes"], 5_000_000_000 if rows == 32768 else 7_000_000_000
            )
            (case,) = d["cases"]
            self.check_live(
                case, ref["cases"][0], d.get("packed_bytes", size * 28672), rows=rows
            )
            self.assertTrue(case["fused_rank"])
            self.assertEqual(
                (case["width"], case["fan"], case["temperature"]), (width, 2, 0.1)
            )
            if size == N:
                self.assertEqual(d["checked_during_prompt"], 1792)
                self.assertEqual(d["checked_bytes"], d["packed_bytes"])
                self.assertEqual(d["build_sha256"], ref["build_sha256"])

    def test_batched_rank_boundary(self):
        d, _ = load(f"dynamic/rank-boundary-{N}.json")
        baseline, _ = load(f"dynamic/live-boundary-{N}.json")
        for k in (
            "suite",
            "identity",
            "manifest_sha256",
            "build_sha256",
            "reference_sha256",
            "packed_bytes",
            "checked_bytes",
            "checked_during_prompt",
        ):
            self.assertEqual(d[k], baseline[k])
        self.assertEqual(len(d["cases"]), 4)
        self.assertLess(d["peak_bytes"], 5_000_000_000)
        for case, ref in zip(d["cases"], baseline["cases"], strict=True):
            self.assertEqual(case["width"], 16)
            self.assertTrue(case["fused_rank"])
            self.check_live(case, ref, d["packed_bytes"], rows=32768)

    def test_long_control(self):
        r, digest = load(f"dynamic/extended-{N}.json")
        short, anchor = load(f"dynamic/reference-{N}.json")
        self.assertEqual(
            digest, "197e24976bc3ab26f87a67170fcb6589d4710f106957a0f08c596eec17c5b1a9"
        )
        self.assertEqual(r["steps"], 64)
        self.assertEqual(r["anchor_sha256"], anchor)
        self.assertEqual(r["method"], "stock_independent_suffixes")
        for k in ("identity", "build_sha256", "manifest_sha256", "packed_bytes"):
            self.assertEqual(r[k], short[k])
        self.assertEqual(r["packed_read"], 64 * r["packed_bytes"])
        self.assertEqual(r["decoded_bytes"], 64 * N * 28672)
        self.assertEqual(len(r["elapsed_s"]), 64)
        self.assertEqual(r["elapsed_s"], sorted(set(r["elapsed_s"])))
        self.assertEqual(r["cases"][0]["scores"][:32], short["scores"])
        self.assertEqual(r["cases"][0]["prompt_sha256"], short["prompt_sha256"])
        self.assertEqual([c["prompt_tokens"] for c in r["cases"]], [19, 28, 29, 42])
        self.assertEqual(len({c["prompt_sha256"] for c in r["cases"]}), 4)
        for i, c in enumerate(r["cases"]):
            self.assertEqual(c["prompt"], i)
            self.assertEqual(len(c["scores"]), 64)
            for j, score in enumerate(c["scores"]):
                self.assertTrue(0 <= score["token"] < 151936)
                self.assertEqual(score["logits_elements"], 151936)
                self.assertEqual(
                    score["hidden_elements"],
                    1536 * (c["prompt_tokens"] if j == 0 else 1),
                )
                for field in ("hidden_sha256", "logits_sha256"):
                    self.assertEqual(len(bytes.fromhex(score[field])), 32)

    def test_first_layer_table_removes_only_first_layer_reads(self):
        for n in (65536, 130560, N):
            report, _ = load(f"dynamic/table-{n}.json")
            ref, _ = load(f"dynamic/rank-{n}.json")
            for k in ("suite", "manifest_sha256", "reference_sha256", "identity"):
                self.assertEqual(report[k], ref[k])
            c = report["cases"][0]
            base = ref["cases"][0]
            self.assertEqual(c["sample_sha256"], base["sample_sha256"])
            self.assertEqual(c["refresh"], base["refresh"])
            self.assertEqual(c["width"], base["width"])
            self.assertEqual(
                [r["nodes"] for r in c["rounds"]], [r["nodes"] for r in base["rounds"]]
            )
            self.check_live(
                c,
                base,
                report.get("packed_bytes", n * 28672),
                rows=32768,
                table_bytes=1_618_679_108 if n == N else n * 1024,
            )
            if n == N:
                self.assertEqual(report["checked_during_prompt"], 1792)
                self.assertEqual(report["checked_bytes"], 45_124_044_308)
                self.assertEqual(c["table_bytes"], base["table_bytes"])
                self.assertLess(c["table_bytes"], 31_000_000)
                self.assertEqual(
                    base["kv_bytes_read"] - c["kv_bytes_read"],
                    len(c["rounds"]) * 1_618_679_108,
                )

    def test_checked_table_across_longer_prompts(self):
        report, _ = load(f"dynamic/table-extended-{N}.json")
        reference, ref_hash = load(f"dynamic/extended-{N}.json")
        self.assertEqual(report["suite"], "extended")
        self.assertEqual(report["reference_sha256"], ref_hash)
        for field in ("identity", "build_sha256", "manifest_sha256", "packed_bytes"):
            self.assertEqual(report[field], reference[field])
        self.assertEqual(report["identity"]["tokens"], N)
        self.assertEqual(report["checked_during_prompt"], 1792)
        self.assertEqual(report["checked_bytes"], 45_124_044_308)
        self.assertEqual(len(report["cases"]), 4)
        for index, (case, baseline) in enumerate(
            zip(report["cases"], reference["cases"], strict=True)
        ):
            self.assertEqual(case["prompt"], index)
            self.assertEqual(
                (case["width"], case["fan"], case["temperature"]), (16, 2, 0.1)
            )
            self.assertTrue(case["fused_rank"])
            self.check_live(
                case,
                {**baseline, "tokens": reference["identity"]["tokens"]},
                report["packed_bytes"],
                band=16384,
                steps=64,
                table_bytes=1_618_679_108,
            )
            self.assertEqual(case["dictionary_entries"], 21161)
            self.assertEqual(case["table_bytes"], 30_057_476)
        self.assertEqual(sum(len(c["scores"]) for c in report["cases"]), 256)
        self.assertLess(report["peak_bytes"], 7_000_000_000)
        fresh = report["cases"][1:]
        self.assertEqual(round(median(c["decode_tps"] for c in fresh), 3), 0.345)
        self.assertEqual(round(report["peak_bytes"] / 1e9, 2), 6.14)
        self.assertEqual(
            [
                next(
                    (i + 1 for i, s in enumerate(c["scores"]) if s["token"] == 151643),
                    None,
                )
                for c in report["cases"]
            ],
            [7, 3, 9, 7],
        )

    def test_known_path_cost_cannot_be_mistaken_for_generation(self):
        report, _ = load(f"dynamic/verification-cost-{N}.json")
        ref, expected = load(f"dynamic/reference-{N}.json")
        self.assertEqual(report["tokens"], N)
        self.assertEqual(report["method"], "verification_only_known_inputs")
        self.assertEqual(report["reference_sha256"], expected)
        self.assertGreater(report["setup_s"], 0)
        self.assertTrue(0 < report["process_peak_bytes"] < 7_000_000_000)
        self.assertNotIn("decode_tps", report)
        # Both tile sizes get an early and late trial. Each trial uses the
        # same input chain. Each score predicts the following token.
        a, b = 16384, 65536
        schedule = [
            (width, tile)
            for width, tiles in ((16, (a, b)), (12, (b, a)), (31, (a, b)))
            for tile in (*tiles, *reversed(tiles))
        ]
        for row, (w, tile) in zip(report["measurements"], schedule, strict=True):
            self.assertEqual((row["known_inputs"], row["tile_rows"]), (w, tile))
            self.assertEqual(row["packed_read"], ref["packed_bytes"])
            self.assertTrue(0 <= row["wait_s"] < row["seconds"])
            self.assertEqual(
                row["scores_sha256"],
                sha256(
                    json.dumps(ref["scores"][1 : 1 + w], sort_keys=True).encode()
                ).hexdigest(),
            )
            self.assertNotIn("decode_tps", row)

        for width, expected_times in (
            (12, [8.07, 7.98]),
            (16, [9.15, 7.75]),
            (31, [18.48, 16.28]),
        ):
            self.assertEqual(
                [
                    round(
                        median(
                            r["seconds"]
                            for r in report["measurements"]
                            if r["known_inputs"] == width and r["tile_rows"] == size
                        ),
                        2,
                    )
                    for size in (16384, 65536)
                ],
                expected_times,
            )

    def test_wider_tiles_preserve_256_scores_and_all_41_trees(self):
        small, _ = load(f"dynamic/table-extended-{N}.json")
        report, _ = load(f"dynamic/tile-extended-{N}.json")
        for key in (
            "identity",
            "build_sha256",
            "manifest_sha256",
            "packed_bytes",
            "suite",
            "reference_sha256",
            "checked_during_prompt",
            "checked_bytes",
        ):
            self.assertEqual(report[key], small[key])
        self.assertTrue(0 < report["peak_bytes"] < 7_000_000_000)
        self.assertGreater(report["setup_s"], 0)
        for case, old in zip(report["cases"], small["cases"], strict=True):
            self.check_live(
                case,
                old,
                report["packed_bytes"],
                band=16384,
                steps=64,
                table_bytes=1_618_679_108,
                tile_rows=65536,
            )
            for key in (
                "prompt",
                "width",
                "fan",
                "temperature",
                "fused_rank",
                "table_bytes",
                "dictionary_entries",
                "sample_sha256",
                "table_verification",
                "refresh",
            ):
                self.assertEqual(case[key], old[key])
            for a, b in zip(case["rounds"], old["rounds"], strict=True):
                for field in ("nodes", "chosen", "released"):
                    self.assertEqual(a[field], b[field])
        self.assertEqual(sum(len(c["rounds"]) for c in report["cases"]), 41)
        fresh = report["cases"][1:]
        self.assertEqual(round(median(c["decode_tps"] for c in fresh), 3), 0.434)
        self.assertEqual(round(median(c["first_s"] for c in fresh), 2), 16.79)
        self.assertEqual(round(report["peak_bytes"] / 1e9, 2), 6.10)
        cases = report["cases"]
        self.assertEqual(round(sum(c["total_s"] for c in cases), 2), 605.97)
        self.assertEqual(
            round(median(r["verify_s"] for c in cases for r in c["rounds"]), 2), 11.71
        )
        gaps = []
        for c in cases:
            times = [c["first_s"]] + [row["emitted_s"] for row in c["rounds"]]
            gaps.extend(b - a for a, b in pairwise(times))
        self.assertEqual(round(max(gaps), 2), 14.31)

    def test_verify_before_releasing_a_stop(self):
        report, _ = load(f"dynamic/eos-{N}.json")
        long, _ = load(f"dynamic/tile-extended-{N}.json")
        self.assertEqual(report["stop_id"], 151643)
        for k in (
            "identity",
            "build_sha256",
            "manifest_sha256",
            "packed_bytes",
            "suite",
            "reference_sha256",
            "checked_bytes",
            "checked_during_prompt",
        ):
            self.assertEqual(report[k], long[k])
        self.assertGreater(report["setup_s"], 0)
        self.assertTrue(0 < report["peak_bytes"] < 7_000_000_000)
        for case, full, end in zip(
            report["cases"], long["cases"], (7, 3, 9, 7), strict=True
        ):
            for k in (
                "prompt",
                "width",
                "fan",
                "temperature",
                "sample_sha256",
                "fused_rank",
            ):
                self.assertEqual(case[k], full[k])
            target = {**full, "scores": full["scores"][:end]}
            self.check_live(
                case,
                target,
                report["packed_bytes"],
                band=16384,
                steps=end,
                table_bytes=1_618_679_108,
                tile_rows=65536,
            )
            tokens = [s["token"] for s in case["scores"]]
            self.assertEqual(tokens.index(report["stop_id"]), end - 1)
            for row in case["rounds"]:
                self.assertTrue(0 <= row["forecasts"] <= len(row["nodes"]))
                self.assertNotIn(report["stop_id"], [t[1] for t in row["nodes"]])
        self.assertEqual(sum(len(c["scores"]) - 1 for c in report["cases"]), 22)
        self.assertEqual([len(c["rounds"]) for c in report["cases"]], [1, 1, 1, 2])
        self.assertEqual(round(report["setup_s"], 2), 1.98)
        self.assertEqual(round(report["peak_bytes"] / 1e9, 2), 6.10)
        self.assertEqual(round(median(c["first_s"] for c in report["cases"]), 2), 16.28)
        self.assertEqual(round(median(c["total_s"] for c in report["cases"]), 2), 26.90)
        self.assertEqual(
            [round(c["total_s"], 2) for c in report["cases"]],
            [27.12, 24.60, 26.67, 36.76],
        )
        self.assertEqual(
            [c["kv_bytes_read"] for c in report["cases"]],
            [88_629_409_508] * 3 + [132_134_774_708],
        )
