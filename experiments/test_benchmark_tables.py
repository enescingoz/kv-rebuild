"""Audit published measurements from the saved records with only the standard library."""

import hashlib
import json
import re
import unittest
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DATA = RUNS / "overnight"


def report(name, directory=DATA):
    return json.loads((directory / f"{name}.json").read_bytes())


def gb(size):
    return f"{size / 1e9:.2f} GB"


def peak(name, directory=DATA):
    lines = (directory / f"{name}.time").read_text().splitlines()
    (size,) = (
        line.split()[0] for line in lines if line.endswith("peak memory footprint")
    )
    return gb(int(size))


def cells(page, label):
    """Find a unique row by its visible label, ignoring Markdown links and emphasis."""
    matches = []
    for line in (ROOT / page).read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        text = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", line).replace("**", "")
        key, *values = (s.strip(" 🟢🔴🟡") for s in text.strip("|").split("|"))
        if key == label:
            matches.append(values)
    if len(matches) != 1:
        raise AssertionError(f"{page}: found {len(matches)} rows for {label!r}")
    return matches[0]


def benchmark(label):
    return cells("docs/benchmarks.md", label)


def scores(rows):
    return [(r["prefix"], r["question"], r["scores"]) for r in rows]


class BenchmarkTables(unittest.TestCase):
    def test_linked_evidence_and_guides_exist(self):
        """Keep the README, benchmark tables and reproduction guides navigable."""
        pages = [ROOT / "README.md", ROOT / "experiments/README.md", RUNS / "README.md"]
        pages.extend((ROOT / "docs").glob("*.md"))
        for page in pages:
            body = page.read_text(encoding="utf-8")
            for link in re.findall(r"\]\(([^)\s]+)\)", body):
                if "://" in link:
                    continue
                with self.subTest(page=page.name, link=link):
                    path, _, anchor = link.partition("#")
                    target = (page.parent / path).resolve() if path else page
                    self.assertTrue(target.exists(), f"Missing link target {target}")
                    if anchor and target.suffix == ".md":
                        headings = re.findall(
                            r"^#{1,6} (.+)$",
                            target.read_text(encoding="utf-8"),
                            re.MULTILINE,
                        )
                        self.assertIn(
                            anchor,
                            [
                                re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                                for h in headings
                            ],
                        )

    def test_native_comparison(self):
        stock = report("native-reference")
        digest = hashlib.sha256(
            (DATA / "native-reference.json").read_bytes()
        ).hexdigest()
        build, batch = report("staged-native"), report("native-heads")
        resident = report("native-build")
        for run in (build, batch, resident):
            self.assertEqual(run["identity"], stock["identity"])
            self.assertEqual(run["reference_sha256"], digest)
        self.assertEqual(
            [r["kv_sha256"] for r in build["layers"]], stock["layer_sha256"]
        )
        self.assertEqual(resident["layers"]["matches"], len(stock["layer_sha256"]))
        self.assertEqual(build["native_blocks_exact"], len(stock["blocks"]))
        self.assertEqual(scores(stock["branches"]), scores(batch["branches"]))
        self.assertEqual(len(batch["branches"]), 15)
        self.assertTrue(all(len(r["scores"]) == 4 for r in batch["branches"]))
        research = RUNS / "research"
        packed = report("seg-131072", research)
        queries = report("seg-131072-query", research)
        for run in (packed, queries):
            self.assertEqual(run["identity"], stock["identity"])
            self.assertEqual(run["reference_sha256"], digest)
        self.assertEqual(queries["packed_bytes"], packed["packed_bytes"])
        self.assertEqual(scores(stock["branches"]), scores(queries["branches"]))
        vectors = [s for r in queries["branches"] for s in r["scores"]]
        tokens = f"{stock['identity']['tokens']:,}"
        expected = {
            "Input tokens": [tokens, tokens],
            "Peak process memory, reference / staged build": [
                peak("native-reference"),
                peak("seg-131072", research),
            ],
            "Peak process memory, separate query batch": [
                "—",
                peak("seg-131072-query", research),
            ],
            "Dense KV stored on disk": [
                "0 GB",
                gb(packed["packed_bytes"] + packed["manifest_bytes"]),
            ],
        }
        for key, n in [
            ("Layers with matching keys and values", len(build["layers"])),
            ("Greedy predictions matched", len(vectors)),
            (
                "BF16 logits matched by digest",
                sum(s["logits_elements"] for s in vectors),
            ),
        ]:
            expected[key] = ["Reference", f"{n:,}/{n:,}"]
        for label, values in expected.items():
            self.assertEqual(benchmark(label), values, label)

    def test_readme_lookup(self):
        data = report("comparisons/lookups", RUNS)
        queries = [sample["fresh"] for sample in data["samples"]]
        correct = sum(q["correct"] for q in queries)
        seconds = median(q["total_seconds"] for q in queries)
        self.assertEqual(correct, data["fresh"]["correct"])
        self.assertEqual(seconds, data["fresh"]["total_seconds"])
        results = cells("README.md", "Search across 4M")[0]
        self.assertIn(f"{correct}/{len(queries)}", results)
        self.assertIn(f"{seconds * 1000:.0f} ms", results)

    def test_native_latency(self):
        samples = [
            report("native-" + mode)["branches"]
            for mode in ("reference", "fork", "single")
        ]
        for prefix in sorted({r["prefix"] for r in samples[0]}):
            times = []
            for rows in samples:
                seconds = [r["seconds"] for r in rows if r["prefix"] == prefix]
                self.assertEqual(len(seconds), 3)
                times.append(f"{median(seconds):.3f} s")
            self.assertEqual(cells("docs/benchmarks.md", f"{prefix:,}")[:3], times)

    def test_extended_storage(self):
        names = ["staged-native", "million-build", "million-extension"]
        native, base, extra = map(report, names)
        self.assertEqual(extra["base_identity"], base["identity"])
        self.assertEqual(extra["suffix"], extra["reopened"])
        self.assertEqual(len(extra["layers"]), 28)
        self.assertTrue(all(r["overlap_exact"] for r in extra["layers"]))
        lengths = [
            native["identity"]["tokens"],
            base["identity"]["tokens"],
            extra["extended_tokens"],
        ]
        sizes = [native["kv_file_bytes"], base["kv_file_bytes"]]
        sizes.append(sizes[-1] + extra["append_kv_bytes"])
        self.assertEqual(
            benchmark("History after this step"), [f"{n:,}" for n in lengths]
        )
        self.assertEqual(
            benchmark("Dense KV files after this step"), list(map(gb, sizes))
        )
        self.assertEqual(benchmark("Peak process footprint"), list(map(peak, names)))

    def test_extended_readers(self):
        reference = report("million-fork")["queries"]
        self.assertEqual(len(reference), 6)
        for mode, label in [
            ("fork", "Buffered, individual"),
            ("mapped", "Memory mapped"),
            ("draft", "Short-window draft"),
            ("batch", "Shared batch"),
            ("single", "One KV head, individual"),
            ("heads", "One KV head, shared batch"),
        ]:
            with self.subTest(reader=mode):
                name = f"million-{mode}"
                run = report(name)
                if "queries" in run:
                    rows = run["queries"]
                    elapsed = sum(r["seconds"] for r in rows)
                    count = sum(r["read_bytes"] for r in rows)
                else:
                    rows = run["branches"]
                    elapsed = run["warm_total_s" if mode == "draft" else "seconds"]
                    count = run["read_bytes"]
                self.assertEqual(scores(rows), scores(reference))
                self.assertEqual(
                    benchmark(label), [peak(name), f"{elapsed:.2f} s", gb(count)]
                )

    def test_first_layer_only(self):
        names = ["aligned-full", "aligned-dictionary", "aligned-gather"]
        reference = report(names[0])["rows"][-1]
        for name in names:
            run = report(name)
            self.assertEqual(run["layers_tested"], 1)
            row = run["rows"][-1]
            self.assertEqual(row["n"], 4194304)
            self.assertEqual(row["kv_sha256"], reference["kv_sha256"])
            self.assertEqual(
                row["outputs"]["512"]["hidden"], reference["outputs"]["512"]["hidden"]
            )
        count = reference["outputs"]["512"]["elements"]
        self.assertIn(f"{count:,}/{count:,}", benchmark("First layer at 4M")[1])
        self.assertEqual(
            cells("docs/attention_checks.md", "Peak process footprint"),
            list(map(peak, names)),
        )

    def test_local_replay(self):
        local = report("continuous", RUNS)
        full = report("dev/continuous-full", RUNS)
        archive = next(s for s in local["storage"] if s["source"] == "python")
        self.assertEqual(archive, full["storage"])
        n = archive["ids_checked"]
        self.assertEqual(n, local["sequential_tokens"])
        self.assertIn(f"{n:,}/{n:,}", benchmark("4M Python archive")[1])
        for row in local["checks"]:
            self.assertEqual(
                (row["kv_bit_mismatches"], row["hidden_bit_mismatches"]), (0, 0)
            )
        checked = len(local["checks"])
        self.assertIn(f"{checked}/{checked}", benchmark("Model state at 71 blocks")[1])
        self.assertEqual(len(full["checks"]), 6)
        for kind in ("greedy", "logits"):
            self.assertFalse(any(r[kind + "_unequal"] for r in full["checks"]))
            n = sum(r[kind + "_checked"] for r in full["checks"])
            self.assertIn(f"{n:,}/{n:,}", benchmark("Predict at six known offsets")[1])

    def test_semantic_replay(self):
        reference = report("semantic-reference")["rows"]
        rows = report("semantic-stream")["rows"]
        hits = correct_steps = steps = 0
        for row, goal in zip(rows, reference, strict=True):
            found = row["found"] == [goal["span"]]
            if found:
                hits += 1
                read = row["read"]["signature"]
                target = goal["reference"]
                self.assertNotEqual(read["kv_sha256"], target["kv_sha256"])
                self.assertNotEqual(read["logits_sha256"], target["logits_sha256"])
                steps += len(target["tokens"])
                correct_steps += sum(
                    x == y
                    for x, y in zip(read["tokens"], target["tokens"], strict=True)
                )
            signature = row["resume"]["signature"] if found else row["oracle_signature"]
            self.assertEqual(signature, goal["reference"])
        self.assertIn(f"{hits}/{len(rows)}", benchmark("Search and restore a state")[1])
        shown = cells("README.md", "Search across 4M")[0]
        self.assertIn(f"{hits}/{len(rows)}", shown)
        self.assertIn(f"{hits / len(rows):.1%}", shown)

        self.assertEqual(
            cells(
                "docs/semantic_rewind.md",
                "Greedy IDs matched at the same generation step",
            ),
            [f"{correct_steps}/{steps}", f"{steps}/{steps}"],
        )

    def test_public_questions(self):
        questions = report("public-qa")["queries"]
        answerable = [q["methods"]["fused"] for q in questions if not q["unanswerable"]]
        for scope in ("own", "mixed"):
            hits = sum(r[scope] <= 10 for r in answerable)
            self.assertIn(
                f"{hits}/{len(answerable)}", benchmark("Public session retrieval")[1]
            )
        answers = [r for r in report("focused-qa")["queries"] if not r["unanswerable"]]
        correct = sum(r["exact"] for r in answers)
        self.assertIn(
            f"{correct}/{len(answers)}", benchmark("Answer from public evidence")[1]
        )

    def test_live_branches(self):
        questions = report("public-qa")["queries"]
        saved = report("conversation-rewind")["rows"]
        checked = [r for r in saved if r.get("sequential")]
        self.assertEqual(len(checked), 13)
        for row in checked:
            self.assertEqual(row["candidate"], row["sequential"])
        for key, label in [
            ("start_kv", "Same starting KV"),
            ("token_sha256", "Same four greedy IDs"),
            ("logits_sha256", "Same complete score sequences"),
        ]:
            matches = sum(r["reread"][key] == r["sequential"][key] for r in checked)
            self.assertEqual(
                cells("docs/semantic_rewind.md", label), [f"{matches}/13", "13/13"]
            )
        for col, name in enumerate(("live-query", "live-api")):
            rows = report(name)["rows"]
            hits = 0
            for row in rows:
                index = row["row"]
                self.assertEqual(row["candidate"], saved[index]["candidate"])
                search = questions[index]["methods"]["fused"]
                self.assertEqual(row["session"], search["sessions"][0])
                hits += search["own"] == 1
            self.assertIn(
                f"{hits}/{len(rows)}", benchmark("Live conversation branches")[1]
            )
            for label, metric in [
                (
                    "All required evidence in the selected session",
                    f"{hits}/{len(rows)}",
                ),
                ("Peak process footprint", peak(name)),
                ("Median search", f"{median(r['search_s'] for r in rows):.2f} s"),
                (
                    "Median through rewind",
                    f"{median(r['search_s'] + r['rewind_s'] for r in rows):.2f} s",
                ),
                (
                    "Median through four predictions",
                    f"{median(r['total_s'] for r in rows):.2f} s",
                ),
            ]:
                self.assertEqual(cells("docs/semantic_rewind.md", label)[col], metric)


if __name__ == "__main__":
    unittest.main()
