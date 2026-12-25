"""Check the new disk experiments against the original stock run without MLX."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "runs"
REF = ROOT / "overnight/native-reference.json"
DATA = ROOT / "research"


class ReaderControl(unittest.TestCase):
    def test_extra_user_turns(self):
        trial = json.loads((DATA / "extra-88.json").read_bytes())
        frozen = json.loads((DATA / "extra-input.json").read_bytes())
        self.assertEqual(trial["inputs"], frozen)
        self.assertEqual(
            frozen["reference"],
            sha256((DATA / "marked-402.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(frozen["questions"], 88)
        v = trial["results"]
        self.assertEqual(v["clean"]["exact"], frozen["baseline"]["clean"])
        self.assertLess(v["low"]["overlap"], v["high"]["overlap"])
        for k, n, marked in (("clean", 41, 26), ("low", 35, 24), ("high", 34, 20)):
            item = v[k]
            self.assertEqual(item["rows"], 88)
            self.assertEqual(item["shown_marked"], 88)
            self.assertEqual(item["exact"], n)
            self.assertEqual(item["exact_marked"], marked)
            self.assertEqual(n, 41 + item.get("gained", 0) - item.get("lost", 0))
        self.assertEqual(v["high"]["gained_vs_previous"], 1)
        self.assertEqual(v["high"]["lost_vs_previous"], 2)

    def test_first_answer_by_selector(self):
        before = previous = None
        for name, coverage, exact, supported, refused in (
            ("short5-4b", 336, 154, 93, 4),
            ("mini5-4b", 369, 160, 100, 2),
        ):
            raw = (DATA / f"{name}.json").read_bytes()
            answer = json.loads(raw)
            check = json.loads((DATA / f"{name}-audit.json").read_bytes())
            self.assertEqual(check["sha256"]["trial"], sha256(raw).hexdigest())
            self.assertEqual(check["sha256"]["pack"], answer["sha256"]["pack"])
            stages = check["stages"]
            self.assertEqual(
                stages["cited_turn"]["n"] + stages["uncited_turn"]["n"], coverage
            )
            self.assertEqual(stages["missing_answer"]["unknown"], refused)
            self.assertEqual(len(answer["queries"]), 500)
            rows = [q for q in answer["queries"] if not q["unanswerable"]]
            self.assertEqual(len(rows), 470)
            self.assertEqual(sum(q["exact"] for q in rows), exact)
            self.assertEqual(
                sum(q["exact"] and q["labelled_turns"] for q in rows), supported
            )
            if before:
                for k in ("dataset", "rankings", "script", "reader"):
                    self.assertEqual(previous[k], answer["sha256"][k])
                pairs = list(zip(before, rows, strict=True))
                self.assertTrue(all(a["row"] == b["row"] for a, b in pairs))
                self.assertEqual(
                    sum(b["exact"] and not a["exact"] for a, b in pairs), 20
                )
                self.assertEqual(
                    sum(a["exact"] and not b["exact"] for a, b in pairs), 14
                )
            previous = answer["sha256"]
            before = rows

    def test_privileged_turn_selection(self):
        frozen = DATA / "marked-input.json"
        report = json.loads((DATA / "marked-402.json").read_bytes())
        self.assertEqual(report["frozen"], sha256(frozen.read_bytes()).hexdigest())
        self.assertEqual(report["inputs"], json.loads(frozen.read_bytes()))
        base = report["inputs"]
        self.assertEqual(
            base["trial"],
            sha256((DATA / "strict-reader.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(sum(base["groups"].values()), 500)
        self.assertEqual(base["groups"]["incomplete"], 27)
        values = report["results"]
        all_rows = values["total"]
        self.assertEqual(all_rows["rows"], 402)
        self.assertEqual(all_rows["shown_marked"], all_rows["rows"])
        for field in ("exact", "exact_marked"):
            self.assertEqual(
                all_rows["original_" + field], base["reference"]["complete"][field]
            )
            for v in values.values():
                self.assertEqual(
                    v[field],
                    v["original_" + field] + v[field + "_gained"] - v[field + "_lost"],
                )
        for k in (
            "rows",
            "original_exact",
            "original_exact_marked",
            "exact",
            "exact_marked",
            "marked",
            "invalid",
            "unknown",
        ):
            self.assertEqual(all_rows[k], values["shown"][k] + values["missed"][k])
            self.assertEqual(
                all_rows[k],
                sum(
                    t[k]
                    for g, t in values.items()
                    if g not in {"shown", "missed", "total"}
                ),
            )
        self.assertEqual((all_rows["exact"], all_rows["exact_marked"]), (161, 128))
        multi = values["multi-session"]
        self.assertEqual(
            (multi["rows"], multi["original_exact"], multi["exact"]), (111, 21, 46)
        )

    def test_restricted_memory_and_absence(self):
        trial = DATA / "strict-reader.json"
        base = json.loads(trial.read_bytes())["results"]["restricted"]
        replay = json.loads((DATA / "absence.json").read_bytes())
        self.assertEqual(replay["trial"], sha256(trial.read_bytes()).hexdigest())
        self.assertEqual(sum(v["rows"] for v in base.values()), 500)
        self.assertEqual(sum(v["cited_later"] for v in base.values()), 0)
        for group, old in base.items():
            new = replay["groups"][group]
            self.assertEqual(new["questions"], old["rows"])
            self.assertEqual(new["original_answers"], old["answered"])
            self.assertEqual(new["answers"] + new["withheld"], old["answered"])
            for k in ("invalid", "unknown", "insufficient_history"):
                self.assertEqual(new[k], old[k])
        eligible = base["eligible"]
        self.assertEqual(
            [
                eligible[k]
                for k in ("rows", "shown_marked", "marked", "exact", "exact_marked")
            ],
            [429, 360, 203, 140, 91],
        )
        for k in ("exact", "exact_marked"):
            self.assertEqual(replay["groups"]["eligible"][k], eligible[k])
        self.assertEqual(replay["groups"]["missing"]["answers"], 9)
        self.assertEqual(base["missing"]["answered"], 17)
        for before, kind in (
            ("rows", "questions"),
            ("shown_marked", "available"),
            ("marked", "cited"),
            ("exact_marked", "exact_marked"),
        ):
            self.assertEqual(
                eligible[before],
                sum(t[kind] for t in replay["original_by_type"].values()),
            )

    def test_verified_utterance_calendar(self):
        # Pin the historical result from 05c7c79 and validate current source
        # against a separate rerun of the same questions.
        previous = (DATA / "turn-calendar.json").read_bytes()
        self.assertEqual(
            sha256(previous).hexdigest(),
            "21ab5c2ca9543382bb8cd94475fc648c70afe1025d622d7723c0e9fc01281146",
        )
        self.verify_calendar(json.loads(previous), 14, 13)
        current = json.loads((DATA / "turn-bound.json").read_bytes())
        self.verify_calendar(current, 11, 10)
        for stem, h in current["scripts"].items():
            self.assertEqual(
                sha256(Path(__file__).with_name(stem + ".py").read_bytes()).hexdigest(),
                h,
            )

    def verify_calendar(self, trial, attempts, correct):
        old = DATA / "duration-trial.json"
        ref = json.loads(old.read_bytes())
        self.assertEqual(
            trial["sha256"]["baseline"], sha256(old.read_bytes()).hexdigest()
        )
        self.assertEqual(trial["sha256"]["data"], ref["dataset"])
        self.assertEqual(
            trial["sha256"]["layout"],
            sha256((ROOT / "overnight/public-qa.json").read_bytes()).hexdigest(),
        )
        rows = trial["queries"]
        answered = [r for r in rows if r["used"]]
        self.assertEqual((len(rows), len(answered)), (65, attempts))
        for r, base in zip(rows, ref["queries"], strict=True):
            for key in ("row", "split", "before", "unanswerable"):
                self.assertEqual(r[key], base[key])
            self.assertEqual(bool(r["citations"]), r["used"])
            if not r["used"]:
                self.assertEqual(r["after"], r["before"])
            self.assertEqual(len(r["tape_sha256"]), 64)
            for quote in r["citations"]:
                self.assertEqual(set(quote), {"session", "turn", "span", "header"})
                h, j = quote["header"]
                a, b = quote["span"]
                self.assertTrue(0 <= h < j <= a < b <= r["tokens"])
        self.assertFalse(any(r["unanswerable"] for r in answered))
        self.assertEqual(sum(r["after"] and r["marked"] for r in answered), correct)
        self.assertEqual(trial["routed_correct"], sum(r["after"] for r in answered))
        self.assertEqual(trial["routed_marked"], sum(r["marked"] for r in answered))
        self.assertEqual(trial["routed_complete"], sum(r["complete"] for r in answered))
        self.assertEqual(
            trial["verified_quotes"], sum(len(r["citations"]) for r in rows)
        )
        self.assertEqual(trial["future_sessions"], sum(r["excluded"] for r in rows))
        self.assertEqual(
            trial["median_answered_s"], median(r["seconds"] for r in answered)
        )
        for key in ("before", "after"):
            self.assertEqual(
                trial["summary"][key],
                sum(r[key] for r in rows if not r["unanswerable"]),
            )

    def check_citations(self, name):
        result = json.loads((DATA / f"{name}.json").read_bytes())
        audit = json.loads((DATA / f"{name}-audit.json").read_bytes())
        ranks = json.loads((ROOT / "overnight/public-qa.json").read_bytes())
        prev = json.loads((DATA / "reader-4b.json").read_bytes())
        files = {
            "trial": DATA / f"{name}.json",
            "baseline": DATA / "reader-4b.json",
            "rankings": ROOT / "overnight/public-qa.json",
        }
        for key, path in files.items():
            self.assertEqual(
                audit["sha256"][key], sha256(path.read_bytes()).hexdigest()
            )
        for key in ("rankings", "pack"):
            self.assertEqual(result["sha256"][key], audit["sha256"][key])
        self.assertEqual(result["sha256"]["reader"], prev["sha256"]["reader"])
        self.assertEqual(result["sha256"]["dataset"], audit["sha256"]["data"])
        for key, file in (
            ("script", "citation_trial"),
            ("selection_code", "cited_reader"),
            ("pack_code", "citation_pack"),
            ("retry_code", "retry_trial"),
            ("mask_code", "bounded_citations"),
        ):
            if key in result["sha256"]:
                self.assertEqual(
                    result["sha256"][key],
                    sha256(
                        Path(__file__).with_name(file + ".py").read_bytes()
                    ).hexdigest(),
                )
        self.assertEqual(len(result["queries"]), 500)
        stream = zip(
            result["queries"],
            ranks["queries"],
            audit["queries"],
            prev["queries"],
            strict=True,
        )
        for i, (x, r, y, old) in enumerate(stream):
            for item in (x, r, y, old):
                self.assertEqual(item["row"], i)
            self.assertEqual(x["status"], y["status"])
            self.assertEqual(x["unanswerable"], old["unanswerable"])
            self.assertEqual(x["type"], old["type"])
            self.assertEqual(x["status"] == "answered", bool(x["sources"]))
            self.assertEqual(x["unanswerable"], y["stage"] == "missing_answer")
            if not x["unanswerable"]:
                self.assertEqual(x["exact"], y["exact"])
                self.assertEqual(old["exact"], y["previous_exact"])
                self.assertEqual(x["labelled_turns"], y["stage"] == "cited_turn")
                self.assertEqual(
                    r["methods"]["fused"]["own"] > 5, y["stage"] == "missing_session"
                )
            n = ranks["archives"][x["archive"]]["tokens_verified"]
            self.assertEqual(n, 4_194_304)
            for source in x["sources"]:
                self.assertEqual(set(source), {"span", "session", "turn"})
                self.assertIn(source["session"], r["methods"]["fused"]["sessions"])
                self.assertGreaterEqual(source["turn"], 0)
                a, b = source["span"]
                self.assertTrue(0 <= a < b <= n)
        for name_, stage in audit["stages"].items():
            rows = [r for r in audit["queries"] if r["stage"] == name_]
            self.assertEqual(stage["n"], len(rows))
            for key in ("unknown", "answered", "invalid"):
                self.assertEqual(
                    stage.get(key, 0), sum(r["status"] == key for r in rows)
                )
            if name_ != "missing_answer":
                self.assertEqual(stage["exact"], sum(r["exact"] for r in rows))
                self.assertEqual(
                    stage["gained"],
                    sum(r["exact"] and not r["previous_exact"] for r in rows),
                )
                self.assertEqual(
                    stage["lost"],
                    sum(r["previous_exact"] and not r["exact"] for r in rows),
                )
        pos = [q for q in result["queries"] if not q["unanswerable"]]
        neg = [q for q in result["queries"] if q["unanswerable"]]
        s = result["summary"]
        self.assertEqual((len(pos), len(neg)), (470, 30))
        self.assertEqual(s["invalid"], sum(q["status"] == "invalid" for q in pos + neg))
        self.assertEqual(
            s["correct_refusal"], sum(q["status"] == "unknown" for q in neg)
        )
        self.assertEqual(s["verified_spans"], sum(len(q["sources"]) for q in pos + neg))
        self.assertEqual(s["exact"], sum(q["exact"] for q in pos))
        self.assertEqual(
            s["exact_with_labelled_turns"],
            sum(q["exact"] and q["labelled_turns"] for q in pos),
        )
        return result, audit["stages"]

    def test_first_citation_trial(self):
        result, stages = self.check_citations("citation-4b")
        summary = result["summary"]
        self.assertEqual(
            [
                summary[k]
                for k in (
                    "exact",
                    "labelled_turns",
                    "exact_with_labelled_turns",
                    "correct_refusal",
                    "invalid",
                    "verified_spans",
                )
            ],
            [144, 222, 86, 1, 59, 2232],
        )
        self.assertEqual(
            [
                stages[k]["n"]
                for k in (
                    "missing_session",
                    "missing_turn",
                    "uncited_turn",
                    "cited_turn",
                )
            ],
            [35, 26, 187, 222],
        )

    def test_citation_retries(self):
        previous = DATA / "citation-4b.json"
        original = json.loads(previous.read_bytes())
        combined, stages = self.check_citations("retry-4b")
        self.assertEqual(
            combined["sha256"]["trial"], sha256(previous.read_bytes()).hexdigest()
        )
        retry = []
        for old, row in zip(original["queries"], combined["queries"], strict=True):
            if old["status"] != "invalid":
                self.assertEqual(old, row)
            else:
                retry.append(row)
                self.assertEqual(row["prompt"], old["prompt"])
                self.assertGreater(row["retry_s"], 0)
                self.assertAlmostEqual(row["seconds"], old["seconds"] + row["retry_s"])
        self.assertEqual(len(retry), combined["retried"])
        self.assertEqual(len(retry), 59)
        self.assertEqual(
            sum(x["unanswerable"] and x["status"] == "answered" for x in retry), 8
        )
        self.assertEqual(
            sum(x.get("exact", False) and x["labelled_turns"] for x in retry), 4
        )
        self.assertEqual(stages["missing_answer"]["answered"], 18)
        summary = combined["summary"]
        self.assertEqual(
            [
                summary[k]
                for k in (
                    "exact",
                    "labelled_turns",
                    "exact_with_labelled_turns",
                    "correct_refusal",
                    "invalid",
                    "verified_spans",
                )
            ],
            [148, 228, 90, 5, 21, 2337],
        )

    def test_optional_neural_selection(self):
        ref = DATA / "message-selection.json"
        old = json.loads(ref.read_bytes())
        neural = json.loads((DATA / "message-neural.json").read_bytes())
        hashes = neural["sha256"]
        self.assertEqual(hashes["control"], sha256(ref.read_bytes()).hexdigest())
        for k in ("pack", "data", "trial", "rankings"):
            self.assertEqual(hashes[k], old["sha256"][k])
        for key, script in (
            ("script", "message_neural.py"),
            ("semantic", "semantic.py"),
        ):
            self.assertEqual(
                hashes[key],
                sha256(Path(__file__).with_name(script).read_bytes()).hexdigest(),
            )
        self.assertEqual(neural["questions"], 470)
        base = old["scores"]["model"]
        for suffix, count, alone, joint in (
            ("", 2243, 262, 255),
            ("5", 2350, 369, 354),
            ("10", 4700, 395, 393),
        ):
            for stem, covered in (("minilm", alone), ("fused", joint)):
                result = neural["scores"][stem + suffix]
                self.assertEqual(result["count"], count)
                self.assertEqual(result["complete"], covered)
                self.assertEqual(
                    base["complete"] + result["gained"] - result["lost"], covered
                )
                self.assertLessEqual(result["relevant"], count)

    def test_evidence_and_answers_by_question_type(self):
        groups = {
            "single-session-user": "Single session, user",
            "single-session-assistant": "Single session, assistant",
            "single-session-preference": "Single session, preference",
            "knowledge-update": "Updated information",
            "multi-session": "Multiple sessions",
            "temporal-reasoning": "Temporal reasoning",
        }
        page = (ROOT.parent / "docs/cited_reader.md").read_text()
        trial = json.loads((DATA / "retry-4b.json").read_bytes())["queries"]
        audit = json.loads((DATA / "retry-4b-audit.json").read_bytes())["queries"]
        pairs = list(zip(trial, audit, strict=True))
        self.assertEqual(set(groups), {r["type"] for r in trial})
        for key, title in groups.items():
            rows = [
                (r, a) for r, a in pairs if r["type"] == key and not r["unanswerable"]
            ]
            shown = sum(a["stage"] in ("cited_turn", "uncited_turn") for _, a in rows)
            cited = sum(r["labelled_turns"] for r, _ in rows)
            exact = sum(r["exact"] for r, _ in rows)
            both = sum(r["labelled_turns"] and r["exact"] for r, _ in rows)
            self.assertIn(
                f"| {title} | {len(rows)} | {shown} | {cited} | {exact} | {both} |",
                page,
            )

    def test_archived_date_sources(self):
        dated = json.loads((DATA / "dated-trial.json").read_bytes())
        trial = json.loads((DATA / "duration-trial.json").read_bytes())
        ranking = ROOT / "overnight/public-qa.json"
        self.assertEqual(dated["rankings"], sha256(ranking.read_bytes()).hexdigest())
        refs = json.loads(ranking.read_bytes())
        count = 0
        for x, y in zip(dated["queries"], trial["queries"], strict=True):
            self.assertEqual((x["row"], x["used"]), (y["row"], y["used"]))
            if not x["used"]:
                continue
            self.assertEqual(x["correct"], y["after"])
            self.assertTrue(x["complete"])
            n = refs["archives"][x["archive"]]["tokens_verified"]
            self.assertEqual(n, 4_194_304)
            hits = refs["queries"][x["row"]]["methods"]["fused"]["sessions"]
            for source in x["sources"]:
                self.assertIn(source["session"], hits)
                a, b = source["header"]
                c, d = source["quote"]
                self.assertTrue(0 <= a < b <= c < d <= n)
                count += 1
        self.assertEqual(count, 29)
        self.assertEqual(
            (dated["answered"], dated["complete"], dated["both"]), (19, 19, 18)
        )

    def test_calendar_paired_results(self):
        timed = json.loads((DATA / "duration-trial.json").read_bytes())
        exact = json.loads((DATA / "elapsed-trial.json").read_bytes())
        reader = sha256((DATA / "reader-4b.json").read_bytes()).hexdigest()
        self.assertEqual(exact["sha256"]["reader"], reader)
        self.assertEqual(timed["baseline"], reader)
        for key in ("pack", "tool", "dataset"):
            self.assertEqual(timed[key], exact["sha256"][key])
        self.assertEqual(
            timed["tool"],
            json.loads((DATA / "turn-calendar.json").read_bytes())["scripts"][
                "elapsed_time"
            ],
        )
        self.assertEqual(len(timed["queries"]), 65)
        for x, y in zip(exact["queries"], timed["queries"], strict=True):
            for key in ("row", "split", "used", "unanswerable"):
                self.assertEqual(x[key], y[key])
            if not x["used"]:
                self.assertEqual(y["before"], y["after"])
                self.assertEqual(x["before"], x["after"])
        for trial, expected in ((timed, (10, 24, 7, 14)), (exact, (2, 3, 1, 1))):
            pos = [x for x in trial["queries"] if not x["unanswerable"]]
            held = [x for x in pos if x["split"] == "evaluation"]
            self.assertEqual((len(pos), len(held)), (62, 38))
            self.assertEqual(
                tuple(
                    sum(x[k] for x in group)
                    for group in (pos, held)
                    for k in ("before", "after")
                ),
                expected,
            )
        chosen = [x for x in timed["queries"] if x["used"]]
        self.assertEqual((len(chosen), sum(x["after"] for x in chosen)), (19, 18))
        self.assertEqual(sum(x["accepted_values"] == 2 for x in timed["queries"]), 34)

    def test_search_and_reader_misses(self):
        ranking = ROOT / "overnight/public-qa.json"
        ranks = json.loads(ranking.read_bytes())
        answers = json.loads((DATA / "reader-4b.json").read_bytes())
        self.assertEqual(
            answers["sha256"]["rankings"], sha256(ranking.read_bytes()).hexdigest()
        )
        groups = [[0, 0, 0] for _ in range(3)]
        for i, (r, a) in enumerate(
            zip(ranks["queries"], answers["queries"], strict=True)
        ):
            self.assertEqual((r["row"], a["row"]), (i, i))
            self.assertEqual(r["unanswerable"], a["unanswerable"])
            if a["unanswerable"]:
                continue
            complete = r["methods"]["fused"]["own"] <= 5
            group = 2 if not complete else int(not a["reference_in_evidence"])
            self.assertEqual(a["exact_with_sessions"], complete and a["exact"])
            groups[group][0] += 1
            groups[group][1 if a["exact"] else 2] += 1
        self.assertEqual(groups, [[203, 123, 80], [232, 14, 218], [35, 4, 31]])
        doc = (ROOT.parent / "docs/reader_trial.md").read_text()
        for size, exact, misses in groups:
            self.assertIn(f"| {size} | {exact} | {misses} |", doc)
        total = sum(row[2] for row in groups)
        self.assertIn(f"{total - groups[2][2]} of {total} misses", doc)

    def test_same_questions_and_evidence(self):
        prior = json.loads((ROOT / "overnight/focused-qa.json").read_bytes())
        current = json.loads((DATA / "reader-4b.json").read_bytes())
        for key in ("dataset", "rankings"):
            self.assertEqual(prior["sha256"][key], current["sha256"][key])
        self.assertEqual(prior["sha256"]["script"], current["sha256"]["prompt_script"])
        gained = lost = declined = correct = positive = 0
        for i, (x, y) in enumerate(
            zip(prior["queries"], current["queries"], strict=True)
        ):
            self.assertEqual(i, y["row"])
            self.assertEqual(
                (x["type"], x["unanswerable"]), (y["type"], y["unanswerable"])
            )
            if y["unanswerable"]:
                correct += y["abstained"]
            else:
                self.assertEqual(x["reference_in_evidence"], y["reference_in_evidence"])
                gained += y["exact"] and not x["exact"]
                lost += x["exact"] and not y["exact"]
                declined += y["abstained"]
                positive += y["exact"]
        self.assertEqual(len(current["queries"]), 500)
        self.assertEqual(
            (positive, gained, lost, correct, declined), (141, 57, 26, 14, 35)
        )


class IndependentChecks(unittest.TestCase):
    def run_data(self, name):
        return json.loads((DATA / f"{name}.json").read_bytes())

    def verify_audit(self, build, probe, name):
        src = self.run_data(build)
        test = self.run_data(probe)
        ref = self.run_data(name)
        n = src["tokens_verified"]
        self.assertTrue(test["after_all_tokens"])
        self.assertEqual(test["identity"], src["identity"])
        self.assertEqual(ref["identity"], src["identity"])
        self.assertEqual(test["build_sha256"], ref["build_sha256"])
        for key, source in (("build_sha256", build), ("probe_sha256", probe)):
            self.assertEqual(
                ref[key], sha256((DATA / f"{source}.json").read_bytes()).hexdigest()
            )
        self.assertTrue(ref["passed"])
        self.assertEqual(ref["last"], src["segments"][-1]["last"])
        self.assertEqual(ref["anchor_tokens"] + ref["independently_computed_rows"], n)
        self.assertEqual(len(ref["layer_sha256"]), 28)
        self.assertEqual(
            ref["layer_sha256"],
            [row["kv_sha256"] for row in src["segments"][-1]["layers"]],
        )
        self.assertEqual(len(ref["branches"]), 3)
        for a, b in zip(ref["branches"], test["branches"], strict=True):
            self.assertEqual(a["prefix"], n)
            self.assertEqual(len(a["scores"]), 4)
            for k in ("scores", "prefix", "question", "input_tokens"):
                self.assertEqual(a[k], b[k])
        self.assertEqual(ref["predictions"], 12)
        return ref

    def check_code(self, report):
        for name, fingerprint in report["implementation"].items():
            file = Path(__file__).with_name(name + ".py")
            self.assertEqual(sha256(file.read_bytes()).hexdigest(), fingerprint)

    def test_disk_rows(self):
        prior = self.run_data("audit-2048")
        for mode in ("stock", "direct", "anchor"):
            report = self.verify_audit(
                "segment-smoke", "probe-2048-after", "disk-" + mode
            )
            self.check_code(report)
            for key in ("last", "branches", "layer_sha256", "context"):
                self.assertEqual(report[key], prior[key])
            self.assertEqual(report["row_storage"], "disk")
            self.assertEqual(report["direct_buffer"], mode != "stock")
            self.assertEqual(report["anchor_tokens"], 1024 if mode == "anchor" else 0)
            width = sum(row["input_tokens"] + 3 for row in prior["branches"])
            self.assertEqual(
                report["bytes_per_checkpoint"],
                (2048 - report["anchor_tokens"] + width) * 1536 * 2,
            )
            if mode == "anchor":
                self.assertEqual(
                    report["anchor_sha256"],
                    sha256((DATA / "stock-1024.json").read_bytes()).hexdigest(),
                )
            else:
                self.assertIsNone(report["anchor_sha256"])
                self.assertEqual(
                    report["hidden_file_sha256"],
                    self.run_data("disk-stock")["hidden_file_sha256"],
                )

    def test_two_heads_at_four_million(self):
        ref = self.run_data("boundary-reference")
        report = self.run_data("stream-boundary")
        self.check_code(report)
        self.assertEqual(
            report["reference_sha256"],
            sha256((DATA / "boundary-reference.json").read_bytes()).hexdigest(),
        )
        for key in (
            "context",
            "identity",
            "layers_tested",
            "control_sha256",
            "kv_sha256",
            "extrapolated",
        ):
            self.assertEqual(report[key], ref[key])
        n = report["identity"]["tokens"]
        self.assertEqual(n, 4194304)
        self.assertEqual(report["cache_bytes"], (n + 512) * 2 * 2 * 128 * 2)
        wide = json.loads((ROOT / "overnight/aligned-full.json").read_bytes())
        target = next(r for r in wide["rows"] if r["n"] == n)["outputs"]["512"]
        pairs = [(report["suffix"], target)]
        for x, y in zip(report["queries"], ref["queries"], strict=True):
            pairs.extend(zip(x, y, strict=True))
        self.assertEqual(len(pairs), 7)
        for x, y in pairs:
            for k in ("elements", "hidden"):
                self.assertEqual(x[k], y[k])
        self.assertEqual(sum(x["elements"] for x, y in pairs), 843264)
        checks = report["attention_widths"]
        self.assertEqual([item["width"] for item in checks], [6, 7, 8])
        self.assertEqual([item["old_unequal"] for item in checks], [18, 21, 21])
        self.assertEqual([item["fixed_unequal"] for item in checks], [0] * 3)
        self.assertEqual(sum(item["values"] for item in checks), 32256)
        (peak,) = (
            int(row.split()[0])
            for row in (DATA / "stream-boundary.time").read_text().splitlines()
            if row.endswith("peak memory footprint")
        )
        self.assertLess(peak, 5_000_000_000)
        self.assertLessEqual(max(report["process_peaks"].values()), peak)
        self.assertGreater(peak, report["cache_bytes"])

    def test_gap_controls_and_rotary_bands(self):
        gap = self.run_data("gap-quality")
        bands = self.run_data("gap-bands")
        self.assertEqual(
            bands["gap_sha256"],
            sha256((DATA / "gap-quality.json").read_bytes()).hexdigest(),
        )
        for r, stem in ((gap, "gap_quality"), (bands, "gap_bands")):
            self.assertEqual(
                r["script"],
                sha256(Path(__file__).with_name(stem + ".py").read_bytes()).hexdigest(),
            )
            self.assertEqual(r["layers"], 28)
        for k, path in (
            ("native", REF),
            ("build", DATA / "seg-131072.json"),
            ("quality", DATA / "quality-786432.json"),
        ):
            self.assertEqual(gap["sha256"][k], sha256(path.read_bytes()).hexdigest())
        self.assertEqual(gap["control"], json.loads(REF.read_bytes())["blocks"][32])
        self.assertEqual(
            gap["input_tape_sha256"], self.run_data("quality-786432")["history_sha256"]
        )
        self.assertEqual(gap["max_physical_rows"], 16896)
        self.assertEqual(gap["positions"], [16384, 131072, 262144, 4193792])
        self.assertEqual(bands["position"], 4193792)
        self.assertEqual(
            bands["bands"],
            {"fast": [0, 24], "slow": [40, 64], "none": [0, 0], "all": [0, 64]},
        )
        self.assertEqual(len(gap["cases"]), 27)
        self.assertEqual(len(bands["cases"]), 18)
        for run, key, totals in (
            (
                gap,
                "position",
                {
                    0: [1183],
                    16384: [1183, 1163],
                    131072: [1186, 1129],
                    262144: [1186, 254],
                    4193792: [1184, 83],
                },
            ),
            (
                bands,
                "band",
                {
                    "slow": [1180, 1138],
                    "fast": [1185, 90],
                    "none": [None, 83],
                    "all": [None, 1163],
                },
            ),
        ):
            for setting, counts in totals.items():
                for h, count in zip((0, 16384), counts, strict=False):
                    rows = [
                        x
                        for x in run["cases"]
                        if x[key] == setting and x["history"] == h
                    ]
                    if count is None:
                        self.assertFalse(rows)
                        continue
                    self.assertEqual(
                        [x["offset"] for x in rows], [1048576, 2097152, 3145728]
                    )
                    self.assertEqual(sum(x["quality"]["targets"] for x in rows), 1533)
                    self.assertEqual(sum(x["quality"]["correct"] for x in rows), count)
        for arm, pos in (("none", 4193792), ("all", 16384)):
            for x in bands["cases"]:
                if x["band"] == arm:
                    r = next(
                        v
                        for v in gap["cases"]
                        if v["history"] == 16384
                        and v["offset"] == x["offset"]
                        and v["position"] == pos
                    )
                    self.assertEqual(x["quality"], r["quality"])
                    self.assertEqual(x["scores"], r["scores"])

    def test_adjusted_keys_against_real_history(self):
        ref = self.run_data("quality-786432")
        control = {
            r["offset"]: r
            for r in ref["cases"]
            if r["kind"] == "held_out" and r["prefix"] == 262144
        }
        totals = {"stock": [], "recent": [], "adjusted": []}
        for i in (1048576, 2097152, 3145728):
            name = "slow-" + str(i)
            report = self.run_data(name)
            self.assertEqual(
                report["script"],
                sha256(
                    Path(__file__).with_name("slow_keys.py").read_bytes()
                ).hexdigest(),
            )
            for k, file in (
                ("build", "seg-262144"),
                ("audit", "audit-262144"),
                ("quality", "quality-786432"),
            ):
                self.assertEqual(
                    report["sha256"][k],
                    sha256((DATA / (file + ".json")).read_bytes()).hexdigest(),
                )
            self.assertEqual(
                [
                    report[k]
                    for k in ("tokens", "factor", "keep_recent", "first_pair", "layers")
                ],
                [262144, 16, 16384, 40, 28],
            )
            self.assertEqual(
                report["packed_bytes_read"], self.run_data("seg-262144")["packed_bytes"]
            )
            (row,) = report["cases"]
            self.assertEqual(row["offset"], i)
            self.assertEqual(row["stock"]["scores"], control[i]["scores"])
            self.assertEqual(row["stock"]["quality"], control[i]["history"])
            self.assertNotEqual(
                row["adjusted"]["scores"]["logits_sha256"],
                row["stock"]["scores"]["logits_sha256"],
            )
            for arm, counts in totals.items():
                self.assertEqual(row[arm]["quality"]["targets"], 511)
                counts.append(row[arm]["quality"]["correct"])
            for arm in ("stock", "recent"):
                self.assertLess(
                    row["adjusted"]["quality"]["mean_nll"],
                    row[arm]["quality"]["mean_nll"],
                )
        self.assertEqual(
            totals,
            {
                "stock": [39, 33, 62],
                "recent": [229, 192, 267],
                "adjusted": [318, 312, 375],
            },
        )

    def test_swapped_digit_pairs(self):
        seeds = (60241, 60242, 60243)
        sources = set()
        sums = {
            arm: [0, 0, 0] for arm in ("adjacent", "distant", "fast", "slow", "all")
        }
        for seed in seeds:
            report = self.run_data(f"swapped-{seed}")
            self.assertEqual(
                report["script"],
                sha256(
                    Path(__file__).with_name("swapped_facts.py").read_bytes()
                ).hexdigest(),
            )
            self.assertEqual(
                report["inputs"]["model.safetensors"],
                self.run_data("audit-262144")["identity"]["weights_sha256"],
            )
            self.assertEqual(report["physical_history"], 4096)
            self.assertEqual(report["far"], 4193792)
            self.assertEqual(report["checked_layers"], 28)
            self.assertEqual(report["width"], 14)
            f = report["fixture"]
            self.assertEqual(f["seed"], seed)
            sources.update(f["history_hashes"])
            self.assertEqual(
                sorted(f["positions"]), [272 * i + 7 for i in range(1, 11)]
            )
            self.assertEqual(len(set(f["question_hashes"])), 10)
            a, b = f["labels"]
            self.assertEqual(sorted(a), list(range(10)))
            self.assertEqual(sorted(b), sorted(a))
            self.assertTrue(all(x != y for x, y in zip(a, b, strict=True)))
            before, after, omitted = report["rows"]
            for row in report["rows"]:
                self.assertEqual(row["all"], row["adjacent"])
            for arm, totals in sums.items():
                score = report["summary"][arm]
                correct = both = positive = omissions = 0
                for i, (left, right, empty) in enumerate(
                    zip(before[arm], after[arm], omitted[arm], strict=True)
                ):
                    d1, d2 = f["digits"][a[i]], f["digits"][b[i]]
                    x = left["top"] == d1
                    y = right["top"] == d2
                    correct += x + y
                    both += x and y
                    omissions += empty["top"] in (d1, d2)
                    positive += (
                        left["digit_logits"][a[i]] > left["digit_logits"][b[i]]
                        and right["digit_logits"][b[i]] > right["digit_logits"][a[i]]
                    )
                self.assertEqual(
                    [
                        score[k]
                        for k in (
                            "correct",
                            "both",
                            "margin_reversals",
                            "omission_hits_either",
                        )
                    ],
                    [correct, both, positive, omissions],
                )
                totals[0] += correct
                totals[1] += both
                totals[2] += positive
        self.assertEqual(len(sources), 9)
        self.assertEqual(sums["adjacent"], sums["all"])

        self.assertEqual(sums["adjacent"], [58, 28, 30])
        self.assertEqual(sums["distant"], [6, 0, 0])
        self.assertEqual(sums["fast"], [6, 0, 0])
        self.assertEqual(sums["slow"], [41, 16, 21])

    def test_rare_identifier_readback(self):
        seen = []
        baseline = None
        for pair in range(4):
            row = self.run_data(f"passage-{pair}")
            self.assertEqual(
                (row["layers"], row["width"], row["prefix"]), (28, 32, 262144)
            )
            self.assertEqual(
                row["packed_bytes_read"], self.run_data("seg-262144")["packed_bytes"]
            )
            for key, ref in (
                ("build", "seg-262144"),
                ("audit", "audit-262144"),
                ("quality", "quality-786432"),
            ):
                self.assertEqual(
                    row["sha256"][key],
                    sha256((DATA / (ref + ".json")).read_bytes()).hexdigest(),
                )
            for code, value in row["scripts"].items():
                self.assertEqual(
                    value,
                    sha256(
                        Path(__file__).with_name(code + ".py").read_bytes()
                    ).hexdigest(),
                )
            if baseline is None:
                baseline = row["plan"]
            self.assertEqual(row["plan"], baseline)
            self.assertEqual(
                [x["index"] for x in row["results"]], [pair * 2, pair * 2 + 1]
            )
            for result in row["results"]:
                example = row["plan"][result["index"]]
                self.assertEqual(example["position"] // 16384, result["index"])
                block = example["position"] // 512
                self.assertEqual(block, (example["position"] - 32) // 512)
                self.assertEqual(example["source_block"], block)
                self.assertEqual(example["neighbor_block"], block - 1)
                for arm in ("stock", "adjusted"):
                    group = result[arm]
                    for k in ("margin", "logprob"):
                        self.assertEqual(
                            group[k + "_difference"],
                            group["without_neighbor"][k] - group["without_source"][k],
                        )
                    for mode in ("full", "without_source", "without_neighbor"):
                        chance = group[mode]
                        self.assertLessEqual(chance["logprob"], 0)
                        if chance["margin"] != 0:
                            self.assertEqual(chance["correct"], chance["margin"] > 0)
                        self.assertEqual(chance["rank"] == 1, chance["margin"] >= 0)
                seen.append(result)
        self.assertEqual(len({r["cue_sha256"] for r in baseline}), 8)
        self.assertEqual(len(seen), 8)

        for arm, count in (("stock", 4), ("adjusted", 8)):
            rows = [r[arm] for r in seen]
            self.assertFalse(any(r["full"]["correct"] for r in rows))
            self.assertEqual(sum(r["margin_difference"] > 0 for r in rows), count)
            self.assertEqual(
                sum(r["full"]["margin"] > r["without_source"]["margin"] for r in rows),
                count,
            )

    def test_verbatim_coverage(self):
        row = self.run_data("quote-trial")
        self.assertEqual(
            row["control_sha256"],
            sha256((DATA / "boundary-reference.json").read_bytes()).hexdigest(),
        )
        for stem, h in row["scripts"].items():
            self.assertEqual(
                h,
                sha256(Path(__file__).with_name(stem + ".py").read_bytes()).hexdigest(),
            )
        self.assertEqual(row["rare"]["scope_tokens"], 262144)
        self.assertEqual(
            row["rare"]["counts"]["32"],
            {"unique": 8, "one": 8, "eight": 8, "all": 8, "ids": 256},
        )
        sample = row["sampled"]
        self.assertEqual(sample["scope_tokens"], 4194304)
        self.assertEqual(sample["examples"], 1024)
        counts = sample["counts"]
        for k, values in (
            ("one", [591, 883, 976, 1010]),
            ("eight", [331, 619, 806, 919]),
            ("all", [267, 501, 680, 804]),
            ("unique", [175, 310, 417, 500]),
            ("ids", [10121, 18587, 24315, 27957]),
        ):
            self.assertEqual([counts[str(w)][k] for w in (4, 8, 16, 32)], values)

    def test_prompt_width_regression(self):
        report = self.run_data("attention-widths")
        self.assertTrue(report["passed"])
        self.assertEqual(report["layers"], 28)
        self.assertEqual(report["identity"], self.run_data("audit-2048")["identity"])
        for k, file in (("control", "audit-2048"), ("build", "segment-smoke")):
            self.assertEqual(
                report[k + "_sha256"],
                sha256((DATA / (file + ".json")).read_bytes()).hexdigest(),
            )
        widths = [*range(1, 11), 31, 32, 33]
        cases = report["kernels"]
        self.assertEqual(
            [(x["prefix"], x["width"]) for x in cases],
            [
                (p, w)
                for p in (64, 120, 127, 128, 1024, 4096, 8192, 32768, 131072)
                for w in widths
            ],
        )
        self.assertEqual(sum(r["values"] for r in cases), 2087424)
        self.assertEqual(sum(r["old_unequal"] for r in cases), 14705)
        self.assertTrue(all(r["fixed_unequal"] == 0 for r in cases))
        prompts = report["prompts"]
        self.assertEqual(
            [(r["offset"], r["width"]) for r in prompts],
            [(p, w) for p in (0, 1024) for w in widths],
        )
        for row in prompts:
            self.assertEqual(row["fixed"], row["stock"])
            self.assertEqual(row["old"]["token"], row["stock"]["token"])
            for key in ("logits_sha256", "hidden_sha256"):
                self.assertEqual(
                    row["old"][key] != row["stock"][key], 6 <= row["width"] <= 8
                )
        self.assertEqual(sum(r["stock"]["logits_elements"] for r in prompts), 3950336)

    def test_multi_length_audit(self):
        report = self.run_data("prefix-audit-262144")
        control = self.run_data("audit-262144")

        def fingerprint(name):
            return sha256((DATA / f"{name}.json").read_bytes()).hexdigest()

        self.assertEqual(report["control_sha256"], fingerprint("audit-262144"))
        self.assertEqual(report["identity"], control["identity"])
        self.assertEqual(report["context"], control["context"])
        self.assertTrue(report["extrapolated"] and control["passed"])
        self.assertEqual(report["layers_verified"], 28)
        self.assertEqual(
            report["packed_read"], self.run_data("seg-262144")["packed_bytes"]
        )
        self.assertEqual([r["tokens"] for r in report["prefixes"]], [262144, 131072])
        total = 0
        for item in report["prefixes"]:
            n = item["tokens"]
            name = f"probe-{n}-after"
            probe = self.run_data(name)
            build = self.run_data(f"seg-{n}")
            self.assertTrue(probe["after_all_tokens"] and probe["extrapolated"])
            self.assertEqual(item["predictions"], 12)
            self.assertEqual(item["probe_sha256"], fingerprint(name))
            self.assertEqual(item["build_sha256"], fingerprint(f"seg-{n}"))
            self.assertEqual(item["build_sha256"], probe["build_sha256"])
            self.assertEqual(probe["identity"], build["identity"])
            for a, b in zip(item["branches"], probe["branches"], strict=True):
                for key in ("scores", "prefix", "input_tokens", "question"):
                    self.assertEqual(a[key], b[key])
                self.assertEqual(a["prefix"], n)
                self.assertEqual(b["packed_bytes_read"], 4 * build["packed_bytes"])
                total += b["packed_bytes_read"]
            scores = [s for b in item["branches"] for s in b["scores"]]
            self.assertEqual(sum(s["hidden_elements"] for s in scores), 66048)
            self.assertEqual(sum(s["logits_elements"] for s in scores), 1823232)
        self.assertEqual(total, 101_531_650_944)

    def test_from_zero_extended_audit(self):
        audit = self.verify_audit("seg-262144", "probe-262144-after", "audit-262144")
        self.assertEqual(
            audit["context"],
            {
                "max_position_embeddings": 131_072,
                "rope_theta": 1_000_000,
                "rope_scaling": None,
                "use_sliding_window": False,
            },
        )
        self.assertTrue(audit["extrapolated"])
        self.assertEqual(audit["anchor_tokens"], 0)
        self.assertIsNone(audit["anchor_sha256"])
        self.assertEqual(audit["resumed_at_layer"], 0)
        self.assertEqual(audit["independently_computed_rows"], 262_144)
        scores = [s for b in audit["branches"] for s in b["scores"]]
        self.assertEqual(sum(s["logits_elements"] for s in scores), 1_823_232)
        self.assertEqual(sum(s["hidden_elements"] for s in scores), 66_048)
        for name, peak in (
            ("seg-262144", 1.34),
            ("audit-262144", 1.93),
            ("probe-262144-after", 1.39),
            ("fast-262144", 3.62),
            ("mapped-262144", 3.65),
            ("draft-262144", 1.24),
        ):
            rows = (DATA / f"{name}.time").read_text().splitlines()
            (value,) = (
                int(r.split()[0]) for r in rows if r.endswith("peak memory footprint")
            )
            self.assertEqual(round(value / 1e9, 2), peak)
            self.assertLess(value, 5_000_000_000)

    def test_reference_restart(self):
        prior = self.run_data("audit-2048")
        for name, depth in (("checkpoint-2048", 0), ("restart-2048", 28)):
            r = self.verify_audit("segment-smoke", "probe-2048-after", name)
            self.assertEqual(r["checkpoint_layers"], 7)
            self.assertEqual(r["resumed_at_layer"], depth)
            for k in ("layer_sha256", "branches", "last"):
                self.assertEqual(prior[k], r[k])

    def test_extended_build(self):
        packed = self.run_data("seg-262144")
        base = json.loads((ROOT / "overnight/million-build.json").read_bytes())
        self.assertEqual(packed["native_checked"], 131_072)
        self.assertTrue(packed["extrapolated"])
        self.assertEqual(packed["tokens_verified"], 262_144)
        self.assertEqual(packed["packed_bytes"], 5_640_617_700)
        self.assertEqual(
            packed["segments"][:1], self.run_data("seg-131072")["segments"]
        )
        for segment in packed["segments"]:
            self.assertEqual(
                base["suffix_blocks"][str(segment["end"])], segment["last"]
            )
        serial = self.run_data("probe-262144-after")
        self.assertTrue(serial["after_all_tokens"])
        self.assertEqual(serial["suffix"]["scores"], [packed["segments"][-1]["last"]])
        digest = sha256((DATA / "seg-262144.json").read_bytes()).hexdigest()
        self.assertEqual(serial["build_sha256"], digest)
        draft = self.run_data("draft-262144")
        self.assertEqual(draft["build_sha256"], digest)
        self.assertEqual(
            draft["reference_sha256"],
            sha256((DATA / "probe-262144-after.json").read_bytes()).hexdigest(),
        )
        for x, y in zip(serial["branches"], draft["branches"], strict=True):
            self.assertEqual(x["scores"], y["scores"])
            self.assertEqual(x["prefix"], 262_144)
            self.assertEqual(y["prefix"], x["prefix"])
            self.assertEqual((y["accepted"], y["drafted"]), (0, 3))
            self.assertEqual(x["packed_bytes_read"], 4 * packed["packed_bytes"])
            self.assertEqual(
                y["packed_bytes_read"], x["packed_bytes_read"] + y["sparse_bytes_read"]
            )
        doc = (ROOT.parent / "docs/extended_cache.md").read_text().replace("**", "")
        fast = self.run_data("fast-262144")
        self.assertTrue(fast["parallel"] and fast["resident"])
        self.assertEqual(fast["reference_sha256"], draft["reference_sha256"])
        for x, y in zip(serial["branches"], fast["branches"], strict=True):
            for key in ("scores", "prefix", "question", "packed_bytes_read"):
                self.assertEqual(x[key], y[key])
        throughput = median(3 / (b["seconds"] - b["first_s"]) for b in fast["branches"])
        self.assertIn(f"{throughput:.2f} tokens/s", doc)
        mapped = self.run_data("mapped-262144")
        self.assertEqual(mapped["mapped_workers"], 4)
        self.assertTrue(mapped["resident"])
        self.assertEqual(mapped["reference_sha256"], fast["reference_sha256"])
        for x, y in zip(serial["branches"], mapped["branches"], strict=True):
            for key in ("scores", "prefix", "question", "packed_bytes_read"):
                self.assertEqual(x[key], y[key])
        throughput = median(
            3 / (b["seconds"] - b["first_s"]) for b in mapped["branches"]
        )
        self.assertIn(f"{throughput:.2f} tokens/s", doc)
        for run in (serial, draft, fast, mapped):
            cells = [
                f"{median(b[key] for b in run['branches']):.2f} s"
                for key in ("first_s", "seconds")
            ]
            self.assertIn("| " + " | ".join(cells) + " |", doc)
        for f, key in (
            ("bandwidth-262144", "parallel_decode"),
            ("bandwidth-mapped", "mapped_decode"),
        ):
            record = self.run_data(f)
            self.assertEqual(record["build_sha256"], digest)
            self.assertEqual(record["layers_verified"], 28)
            self.assertEqual(record["payload_bytes"], packed["packed_bytes"])
            self.assertEqual(record["unpacked_bytes"], packed["identity"]["kv_bytes"])
            self.assertEqual(len(record["rounds_s"]), 4)
            for col in (key, "read", "decode", "read_nocache"):
                seconds = median(x[col] for x in record["rounds_s"])
                self.assertIn(f"{seconds:.3f} s", doc)

    def test_half_million_readers(self):
        build = self.run_data("seg-524288")
        earlier = self.run_data("seg-262144")
        control = json.loads((ROOT / "overnight/million-build.json").read_bytes())
        self.assertEqual(build["tokens_verified"], 524_288)
        self.assertEqual(build["segments"][:2], earlier["segments"])
        self.assertEqual(len(build["segments"]), 4)
        for i, segment in enumerate(build["segments"], 1):
            self.assertEqual(segment["end"], i * 131_072)
            self.assertEqual(
                segment["last"], control["suffix_blocks"][str(segment["end"])]
            )
        doc = (ROOT.parent / "docs/scaling.md").read_text()
        for n in (
            build["identity"]["kv_bytes"],
            build["packed_bytes"],
            build["manifest_bytes"],
        ):
            self.assertIn(f"{n:,} bytes", doc)

        def peak(name):
            lines = (DATA / f"{name}.time").read_text().splitlines()
            (value,) = (
                int(r.split()[0]) for r in lines if r.endswith("peak memory footprint")
            )
            self.assertLess(value, 5_000_000_000)
            return f"{value / 1e9:.2f} GB"

        self.assertIn(peak("seg-524288"), doc)
        primary = "probe-524288-after"
        reference = self.run_data(primary)
        build_hash = sha256((DATA / "seg-524288.json").read_bytes()).hexdigest()
        ref_hash = sha256((DATA / f"{primary}.json").read_bytes()).hexdigest()
        for name in (
            primary,
            "wide-524288",
            "parallel-524288",
            "fast-524288",
            "mapped-524288",
            "stream-524288",
            "stream-resident-524288",
            "prefetch-524288",
            "prefetch-resident-524288",
        ):
            with self.subTest(reader=name):
                run = self.run_data(name)
                self.assertEqual(run["build_sha256"], build_hash)
                self.assertEqual(run["identity"], build["identity"])
                self.assertTrue(run["after_all_tokens"] and run["extrapolated"])
                self.assertEqual(
                    run["suffix"]["scores"], [build["segments"][-1]["last"]]
                )
                if name != primary:
                    self.assertEqual(run["reference_sha256"], ref_hash)
                if name.startswith("prefetch"):
                    self.assertTrue(run["prefetch"])
                    self.assertFalse(run["prefetch_keys_only"])
                if name.startswith(("stream", "prefetch")):
                    self.assertEqual(run["uncached_workers"], 4)
                branches = run["branches"]
                self.assertEqual(len(branches), 3)
                for a, b in zip(reference["branches"], branches, strict=True):
                    self.assertEqual(b["prefix"], 524_288)
                    self.assertEqual(len(b["scores"]), 4)
                    self.assertEqual(b["packed_bytes_read"], 4 * build["packed_bytes"])
                    for k in ("question", "input_tokens", "scores"):
                        self.assertEqual(a[k], b[k])
                scores = [s for b in branches for s in b["scores"]]
                self.assertEqual(sum(s["logits_elements"] for s in scores), 1_823_232)
                self.assertEqual(sum(s["hidden_elements"] for s in scores), 66_048)
                (row,) = (r for r in doc.splitlines() if f"/{name}.json)" in r)
                timings = [run["open_s"]] + [
                    median(b[k] for b in branches) for k in ("first_s", "seconds")
                ]
                speed = median(3 / (b["seconds"] - b["first_s"]) for b in branches)
                self.assertIn(
                    " | ".join(f"{t:.2f} s" for t in timings)
                    + f" | {speed:.2f} | [{peak(name)}]",
                    row,
                )

    def test_generation_budget(self):
        branches = self.run_data("prefetch-524288")["branches"]
        per_pass = self.run_data("seg-524288")["packed_bytes"]
        for branch in branches:
            self.assertEqual(
                branch["packed_bytes_read"], per_pass * len(branch["scores"])
            )
        per_token = median(
            (b["seconds"] - b["first_s"]) / (len(b["scores"]) - 1) for b in branches
        )
        observed = per_pass / per_token / 1e9
        projected = per_pass * 4_194_304 / branches[0]["prefix"] / 1e9
        doc = (ROOT.parent / "docs/scaling.md").read_text()
        self.assertIn(f"**{observed:.2f} GB/s**", doc)
        self.assertIn(f"**{projected:.2f} GB**", doc)
        self.assertIn(f"**{projected / observed:.2f}×**", doc)

    def test_first_layer_after_all_tokens(self):
        control = ROOT / "overnight/aligned-full.json"
        wide = json.loads(control.read_bytes())
        reference = self.run_data("boundary-reference")
        ref_path = DATA / "boundary-reference.json"
        doc = (ROOT.parent / "docs/first_layer.md").read_text()
        n = 4_194_304
        self.assertEqual(reference["identity"], wide["identity"])
        self.assertEqual(reference["identity"]["tokens"], n)
        self.assertEqual(
            reference["control_sha256"], sha256(control.read_bytes()).hexdigest()
        )
        self.assertEqual(
            reference["kv_sha256"],
            next(row["kv_sha256"] for row in wide["rows"] if row["n"] == n),
        )
        self.assertEqual(reference["context"], self.run_data("audit-262144")["context"])
        for mode in ("reference", "direct", "keys"):
            name = "boundary-" + mode
            run = self.run_data(name)
            self.assertEqual(run["method"], mode)
            self.assertEqual(run["layers_tested"], 1)
            self.assertTrue(run["extrapolated"])
            for key in (
                "identity",
                "context",
                "control_sha256",
                "input_ids",
                "kv_sha256",
            ):
                self.assertEqual(run[key], reference[key])
            if mode != "reference":
                self.assertEqual(
                    run["reference_sha256"], sha256(ref_path.read_bytes()).hexdigest()
                )
                self.assertEqual(run["segments"], 32)
                self.assertEqual(run["packed_bytes_read"], 6 * run["packed_bytes"])
                for key in ("packed_bytes", "packed_bytes_read"):
                    self.assertIn(f"{run[key]:,} bytes", doc)
            self.assertEqual(len(run["queries"]), 3)
            elements = 0
            for prompt, pair, ref in zip(
                run["input_ids"], run["queries"], reference["queries"], strict=True
            ):
                self.assertEqual(len(pair), 2)
                self.assertEqual(prompt[1], [198])
                for ids, a, b in zip(prompt, pair, ref, strict=True):
                    self.assertEqual(a["hidden"], b["hidden"])
                    self.assertEqual(a["elements"], len(ids) * 1536)
                    elements += a["elements"]
            self.assertEqual(elements, 56_832)
            (peak,) = (
                int(row.split()[0])
                for row in (DATA / f"{name}.time").read_text().splitlines()
                if row.endswith("peak memory footprint")
            )
            self.assertEqual(peak < 5_000_000_000, mode == "direct")
            (line,) = (s for s in doc.splitlines() if f"/{name}.json)" in s)
            self.assertIn(f"{peak / 1e9:.2f} GB", line)
            for step in (0, 1):
                duration = median(q[step]["seconds"] for q in run["queries"])
                self.assertIn(f"{duration:.3f} s", line)

    def test_every_original_adjacent_target(self):
        report = self.run_data("cpu-reference-262144")
        for key, path in (
            ("native_sha256", REF),
            ("control_sha256", DATA / "audit-262144.json"),
            ("scorer_sha256", Path(__file__).with_name("reference_quality.py")),
        ):
            self.assertEqual(report[key], sha256(path.read_bytes()).hexdigest())
        self.assertEqual(report["identity"], self.run_data("audit-262144")["identity"])
        self.assertEqual(report["head_device"], "cpu")
        rows = report["scores"]
        self.assertEqual([r["offset"] for r in rows], list(range(0, 262144, 512)))
        self.assertEqual(sum(r["targets"] for r in rows), 262143)
        for index, row in enumerate(rows):
            self.assertEqual(row["targets"], 512 - (index == 511))
            self.assertTrue(0 <= row["within_block"] <= 511)
            self.assertTrue(
                0 <= row["correct"] - row["within_block"] <= row["targets"] - 511
            )
            self.assertGreater(row["nll_sum"], 0)
        checks = report["checks"]
        self.assertEqual([c["end"] for c in checks], [*range(512, 131073, 512), 262144])
        page = (ROOT.parent / "docs/position_quality.md").read_text()
        for key in ("token_match", "hidden_match", "logits_match"):
            self.assertIn(f"{sum(r[key] for r in checks)}/257", page)
        for i in range(0, len(rows), 64):
            subset = rows[i : i + 64]
            hits = sum(r["correct"] for r in subset)
            n = sum(r["targets"] for r in subset)
            loss = sum(r["nll_sum"] for r in subset) / n
            line = (
                f"| {i * 512:,} | {hits:,}/{n:,} | {100 * hits / n:.2f}% | {loss:.3f} |"
            )
            self.assertIn(line, page)

    def test_quality_after_long_histories(self):
        data = self.run_data("quality-786432")
        build = self.run_data("seg-786432")
        control = json.loads((ROOT / "overnight/million-build.json").read_bytes())
        doc = (ROOT.parent / "docs/position_quality.md").read_text()
        self.assertEqual(data["packed_bytes_read"], build["packed_bytes"])
        self.assertEqual(data["identity"], build["identity"])
        self.assertEqual(
            data["build_sha256"],
            sha256((DATA / "seg-786432.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(data["context"], self.run_data("audit-262144")["context"])
        self.assertTrue(data["extrapolated"])
        self.assertEqual(len(data["cases"]), 24)
        offsets = [1048576, 2097152, 3145728]
        original = [c for c in data["cases"] if c["kind"] == "original"]
        matched = {}
        for current, s in zip(original, build["segments"], strict=True):
            n = s["end"]
            self.assertEqual(current["offset"], n - 512)
            self.assertEqual(current["prefix"], n - 512)
            self.assertEqual(current["scores"], s["last"])
            self.assertEqual(current["scores"], control["suffix_blocks"][str(n)])
            if n == 262144:
                self.assertEqual(
                    current["scores"], self.run_data("audit-262144")["last"]
                )
            self.assertIn(
                f"| {n:,} | {current['reset']['correct']}/511 | {current['history']['correct']}/511 |",
                doc,
            )
            cases = [
                r for r in data["cases"] if r["kind"] == "held_out" and r["prefix"] == n
            ]
            self.assertEqual([r["offset"] for r in cases], offsets)
            for row in cases:
                key = row["offset"]
                pair = (row["block_sha256"], row["reset"])
                self.assertEqual(pair, matched.setdefault(key, pair))
            for mode, label in (("reset", "Fresh block"), ("history", f"{n:,}")):
                self.assertTrue(all(r[mode]["targets"] == 511 for r in cases))
                correct = sum(r[mode]["correct"] for r in cases)
                mean = sum(r[mode]["mean_nll"] for r in cases) / 3
                self.assertIn(
                    f"| {label} | {correct:,} | {correct / 1533:.2%} | {mean:.3f} |",
                    doc,
                )

    def test_new_prompts_after_six_segments(self):
        run = self.run_data("probe-786432-after")
        build = self.run_data("seg-786432")
        self.assertEqual(run["identity"], build["identity"])
        self.assertEqual(
            run["build_sha256"],
            sha256((DATA / "seg-786432.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(run["suffix"]["scores"], [build["segments"][-1]["last"]])
        self.assertTrue(run["after_all_tokens"] and run["extrapolated"])
        doc = (ROOT.parent / "docs/scaling.md").read_text()
        self.assertEqual(len(run["branches"]), 3)
        for b in run["branches"]:
            self.assertEqual(b["prefix"], 786_432)
            self.assertEqual(len(b["scores"]), 4)
            self.assertEqual(b["packed_bytes_read"], 4 * build["packed_bytes"])
            self.assertIn(f"{b['packed_bytes_read']:,} packed bytes", doc)
        for key in ("first_s", "seconds"):
            self.assertIn(f"{median(b[key] for b in run['branches']):.2f} s", doc)

    def test_interrupted_append(self):
        build = self.run_data("seg-786432")
        base = self.run_data("seg-524288")
        reference = json.loads((ROOT / "overnight/million-build.json").read_bytes())
        self.assertEqual(build["segments"][:4], base["segments"])
        self.assertEqual(build["tokens_verified"], 786432)
        self.assertEqual(build["resumed_after"], 655360)
        self.assertEqual(build["packed_bytes"], 16_921_544_724)
        self.assertEqual(build["identity"]["kv_bytes"], 22_548_578_304)
        self.assertEqual(len(build["segments"]), 6)
        for i, s in enumerate(build["segments"], 1):
            self.assertEqual(s["end"], i * 131072)
            self.assertEqual(len(s["layers"]), 28)
            self.assertEqual(s["last"], reference["suffix_blocks"][str(s["end"])])
        (peak,) = (
            int(row.split()[0])
            for row in (DATA / "seg-786432.time").read_text().splitlines()
            if row.endswith("peak memory footprint")
        )
        self.assertEqual(round(peak / 1e9, 2), 1.50)

    def test_stock_after_all_ids(self):
        expected = self.run_data("stock-2560")
        baseline = self.run_data("segment-reference")
        for name in ("audit-2048", "audit-anchored"):
            ref = self.verify_audit("segment-smoke", "probe-2048-after", name)
            self.assertEqual(ref["last"], expected["blocks"][3])
            self.assertEqual(ref["layer_sha256"], baseline["layer_sha256"])
            self.assertEqual(ref["anchor_tokens"], 0 if name == "audit-2048" else 1024)
            if name == "audit-anchored":
                self.assertEqual(
                    ref["anchor_sha256"],
                    sha256((DATA / "stock-1024.json").read_bytes()).hexdigest(),
                )
            for a, b in zip(ref["branches"], expected["branches"], strict=True):
                for k in ("scores", "prefix", "question", "input_tokens"):
                    self.assertEqual(a[k], b[k])


class SegmentControls(unittest.TestCase):
    def test_synthetic_capacity_is_separate_from_equivalence(self):
        stress = json.loads((DATA / "capacity-4m.json").read_bytes())
        build = (DATA / "seg-1048576.json").read_bytes()
        source = json.loads(build)
        self.assertIs(stress["synthetic_repeated_kv"], True)
        self.assertIs(stress["history_equivalence_checked"], False)
        self.assertEqual(stress["build_sha256"], sha256(build).hexdigest())
        self.assertEqual(
            stress["audit_sha256"],
            sha256((DATA / "prefix-audit-1048576.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(stress["source"], source["identity"])
        self.assertEqual(stress["unique_packed_bytes"], source["packed_bytes"])
        copies, steps = stress["copies"], stress["steps"]
        self.assertEqual((copies, steps, stress["layers"]), (4, 2, 28))
        self.assertEqual(stress["heads_read"], steps * 2 * stress["layers"])
        self.assertEqual(
            stress["logical_positions"], copies * source["tokens_verified"]
        )
        self.assertEqual(
            stress["logical_packed_bytes"], copies * steps * source["packed_bytes"]
        )
        self.assertEqual(
            stress["decoded_bytes"], copies * steps * stress["source"]["kv_bytes"]
        )
        self.assertEqual(round(stress["first_s"], 2), 43.84)
        self.assertEqual(round(stress["seconds"] - stress["first_s"], 2), 23.92)
        measured = (DATA / "capacity-4m.time").read_text().splitlines()
        (peak,) = [int(s.split()[0]) for s in measured if "peak memory footprint" in s]
        self.assertEqual(round(peak / 1e9, 2), 3.00)

    def test_million_token_scaling_costs(self):
        build = DATA / "seg-1048576.json"
        run = json.loads(build.read_bytes())
        probe = DATA / "probe-1048576-after.json"
        read = json.loads(probe.read_bytes())
        control = json.loads((DATA / "prefix-audit-1048576.json").read_bytes())
        n, target = run["tokens_verified"], run["target_tokens"]
        self.assertEqual((n, target), (1_048_576, 4_194_304))
        check = next(r for r in control["prefixes"] if r["tokens"] == n)
        self.assertEqual(check["build_sha256"], sha256(build.read_bytes()).hexdigest())
        self.assertEqual(check["probe_sha256"], sha256(probe.read_bytes()).hexdigest())
        self.assertEqual(control["layers_verified"], 28)
        self.assertEqual(len(read["branches"]), 3)
        for branch, expected in zip(read["branches"], check["branches"], strict=True):
            self.assertEqual(branch["prefix"], n)
            self.assertEqual(branch["question"], expected["question"])
            self.assertEqual(branch["scores"], expected["scores"])
            self.assertEqual(len(branch["scores"]), 4)
            self.assertEqual(branch["packed_bytes_read"], 4 * run["packed_bytes"])
        self.assertEqual(round(run["packed_bytes"] * target / n / 1e9, 2), 90.25)

        def pairs(count):
            return count * (count + 1) // 2

        durations = [sum(r["seconds"] for r in s["layers"]) for s in run["segments"]]
        self.assertEqual(round(sum(durations)), 24033)
        tail_pairs = pairs(n) - pairs(run["segments"][-2]["end"])
        extra = (pairs(target) - pairs(n)) / 3600
        self.assertEqual(round(extra * sum(durations) / pairs(n)), 100)
        self.assertEqual(round(extra * durations[-1] / tail_pairs), 146)

    def test_boundary(self):
        p = ROOT / "overnight/aligned-full.json"
        ref = json.loads(p.read_bytes())
        row = next(x for x in ref["rows"] if x["n"] == 4_194_304)
        r = json.loads((DATA / "packed-boundary.json").read_bytes())
        self.assertEqual(r["control_sha256"], sha256(p.read_bytes()).hexdigest())
        self.assertEqual(r["identity"], ref["identity"])
        self.assertEqual(r["verified_ids"], 4_194_304)
        self.assertEqual(r["layers_tested"], 1)
        self.assertEqual(r["decoded_layer_bytes"], 4_294_967_296)
        self.assertEqual(r["packed_layer_bytes"], 3_237_457_860)
        b = r["last_block"]
        self.assertEqual(b["elements"], 786_432)
        self.assertEqual(b["kv_sha256"], row["kv_sha256"])
        self.assertEqual(b["hidden"], row["outputs"]["512"]["hidden"])

    def verify_native_build(self, reference, name, probes):
        ref = json.loads(reference.read_bytes())
        path = DATA / f"{name}.json"
        run = json.loads(path.read_bytes())
        self.assertEqual(
            run["reference_sha256"], sha256(reference.read_bytes()).hexdigest()
        )
        self.assertEqual(run["identity"], ref["identity"])
        n = ref["identity"]["tokens"]
        self.assertEqual(run["tokens_verified"], n)
        self.assertEqual(run["native_checked"], n)
        self.assertFalse(run["extrapolated"])
        self.assertEqual(sum(x["stock_blocks"] for x in run["segments"]), n // 512)
        end = run["segments"][-1]
        self.assertEqual(end["end"], n)
        self.assertEqual(end["last"], ref["blocks"][-1])
        self.assertEqual([s["kv_sha256"] for s in end["layers"]], ref["layer_sha256"])
        for reader in probes:
            probe = json.loads((DATA / f"{reader}.json").read_bytes())
            self.assertEqual(
                probe["build_sha256"], sha256(path.read_bytes()).hexdigest()
            )
            self.assertEqual(probe["reference_sha256"], run["reference_sha256"])
            self.assertEqual(probe["identity"], ref["identity"])
            self.assertEqual(probe["suffix"]["scores"], [end["last"]])
            expected = [b for b in ref["branches"] if b["prefix"] == n - 512]
            self.assertEqual(len(expected), 3)
            for b, s in zip(probe["branches"], expected, strict=True):
                for k in ("prefix", "question", "scores"):
                    self.assertEqual(b[k], s[k])

    def test_full_native_prefix(self):
        self.verify_native_build(REF, "seg-131072", ["seg-131072-wide"])

    def test_two_segments(self):
        self.verify_native_build(
            DATA / "segment-reference.json",
            "segment-smoke",
            ["probe-smoke", "probe-smoke-wide"],
        )


class DenseControls(unittest.TestCase):
    def test_smaller_first_layer_groups(self):
        report = json.loads((DATA / "retile-small.json").read_bytes())
        raw = (ROOT / "overnight" / "million-build.json").read_bytes()
        self.assertEqual(report["control_sha256"], sha256(raw).hexdigest())
        self.assertEqual(report["kv_sha256"], json.loads(raw)["layers"][0]["kv_sha256"])
        self.assertEqual(report["layer"], 0)
        self.assertEqual(report["rows"], 2560)
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["heads"]), 2)
        self.assertEqual(sum(r["values"] for r in report["heads"]), 3932160)
        for r in report["heads"]:
            self.assertEqual(r["prior_changed"], 0)
            self.assertGreater(r["later_changed"], 0)
            self.assertEqual(r["perturbed_unequal"], 0)
            self.assertEqual(r["warmup_unequal"], 0)
            self.assertTrue(all(t["unequal"] == 0 for t in r["trials"]))
        for width in (320, 512):
            times = [
                t["seconds"]
                for r in report["heads"]
                for t in r["trials"]
                if t["width"] == width
            ]
            self.assertEqual(len(times), 12)
            self.assertEqual(median(times), report["median_s"][str(width)])
        timing = report["median_s"]
        self.assertEqual(report["speedup"], timing["512"] / timing["320"])
        self.assertEqual(round(100 * (1 - timing["320"] / timing["512"]), 2), 0.57)

    def test_attention_mass_vs_predictions(self):
        path = DATA / "page-holdout.json"
        a = json.loads((DATA / "mass-choices.json").read_bytes())
        control = json.loads(path.read_bytes())
        self.assertEqual(a["control"], sha256(path.read_bytes()).hexdigest())
        self.assertEqual(a["build"], control["build"])
        self.assertTrue(a["teacher_forced"] and a["all_keys_read"])
        self.assertEqual(a["dense_prompt_checks"], 12)
        ref = [pair[1] for pair in control["reference"]]
        self.assertEqual(a["results"]["1.0"]["predictions"], ref)
        self.assertEqual(len(ref), 12)
        self.assertEqual(len(a["results"]), 6)
        for goal, expected in zip(
            (0.9, 0.99, 0.999, 0.9999, 0.99999),
            (14.68, 35.45, 53.19, 66.24, 75.42),
            strict=True,
        ):
            item = a["results"][str(goal)]
            pairs = list(zip(ref, item["predictions"], strict=True))
            self.assertGreaterEqual(item["min_probability"], goal - 1e-9)
            self.assertEqual(
                [i for i, (x, y) in enumerate(pairs) if x["token"] != y["token"]], [0]
            )
            self.assertEqual(item["ids"], 11)
            self.assertEqual(item["full_records"], 0)
            self.assertTrue(all(x != y for x, y in pairs))
            fraction = item["selected_payload_bytes"] / (
                len(ref) * a["repacked_bytes_per_scan"]
            )
            self.assertEqual(fraction, item["fraction"])
            self.assertEqual(round(100 * fraction, 2), expected)

    def setUp(self):
        self.stock = json.loads(REF.read_bytes())

    def read(self, name):
        path = DATA / f"{name}.json"
        run = json.loads(path.read_bytes())
        self.assertEqual(run["reference_sha256"], sha256(REF.read_bytes()).hexdigest())
        self.assertEqual(run["identity"], self.stock["identity"])
        peaks = [
            int(line.split()[0])
            for line in path.with_suffix(".time").read_text().splitlines()
            if line.endswith("peak memory footprint")
        ]
        self.assertEqual(len(peaks), 1)
        self.assertTrue(0 < peaks[0] < 5_000_000_000)
        return run

    def test_all_28_layers(self):
        r = self.read("packed-control")
        self.assertEqual(r["layer_sha256"], self.stock["layer_sha256"])
        self.assertEqual(len(r["layer_sha256"]), 28)
        self.assertEqual(r["decoded_bytes"], self.stock["identity"]["kv_bytes"])
        self.assertEqual(r["payload_bytes"] + r["manifest_bytes"], 2820365612)

    def test_packed_branches(self):
        for name in ("packed-staged", "packed-parallel"):
            r = self.read(name)
            self.assertEqual(r.get("parallel", False), name == "packed-parallel")
            self.assertTrue(r["passed"] and r["direct"])
            self.assertFalse(r["resident"])
            self.assertEqual(r["packed_bytes_read"], 11_281_412_848)
            self.assertEqual(r["read_bytes"], 14_973_665_280)
            self.assertEqual(r["packed_bytes"], 2_820_353_212)
            for b, s in zip(r["branches"], self.stock["branches"], strict=True):
                for k in ("prefix", "question", "scores"):
                    self.assertEqual(b[k], s[k])

    def test_single_request_table(self):
        doc = (ROOT.parent / "docs/packed_attention.md").read_text(encoding="utf-8")
        cases = [self.read(f"{kind}-single")["branches"] for kind in ("copy", "direct")]
        for prefix in sorted({b["prefix"] for b in self.stock["branches"]}):
            cells = [f"{prefix:,}"]
            for key in ("first_s", "seconds"):
                for sample in cases:
                    seconds = median(b[key] for b in sample if b["prefix"] == prefix)
                    cells.append(f"{seconds:.3f} s")
            self.assertIn("| " + " | ".join(cells) + " |", doc.replace("**", ""))

    def test_prediction_hidden_and_logit_fingerprints(self):
        for name in (
            "copy-resident",
            "direct-batch",
            "copy-staged",
            "direct-staged",
            "copy-single",
            "direct-single",
        ):
            with self.subTest(name=name):
                r = self.read(name)
                self.assertEqual(r["direct"], name.startswith("direct"))
                self.assertEqual(r["resident"], not name.endswith("staged"))
                serial = name.endswith("single")
                self.assertEqual(r.get("serial", False), serial)
                self.assertTrue(r["passed"])
                prefixes = []
                for b, s in zip(r["branches"], self.stock["branches"], strict=True):
                    for k in ("prefix", "question", "scores"):
                        self.assertEqual(b[k], s[k])
                    prefixes.append(b["prefix"])
                self.assertEqual(len(prefixes), 15)
                n = sum(prefixes) if serial else max(prefixes)
                self.assertEqual(r["read_bytes"], n * 28672 * 4)


if __name__ == "__main__":
    unittest.main()
