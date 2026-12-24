"""Check time boundaries, refusal decisions, source ownership and saved counts."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from citation_audit import digest
from reader_choices import answer, choose, cited_scores, run
from test_turn_calendar import FIRST, LAST, NOW, QUOTE, Q, history
from time_scope import rank, visible
from turn_calendar import ask

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "runs" / "research"


class TemporalTests(unittest.TestCase):
    def test_prepared_challenges(self):
        path = HERE / "fixtures/calendar_actors.json"
        self.assertEqual(
            digest(path),
            "b2bf68476e47ab4f6cca82e989bcded8ed7f6c52b2aa081af6680b83546a897d",
        )
        cases = json.loads(path.read_bytes())
        self.assertEqual(
            (len(cases), sum(c["expected"] is None for c in cases)), (36, 19)
        )
        for row in cases:
            with self.subTest(kind=row["kind"]):
                inputs = history(*row["entries"])
                found = ask(*inputs, row["question"], NOW)
                self.assertEqual(found[0] if found else None, row["expected"])
                if found:
                    tape, tok, _, dates, sessions = inputs
                    for src in found[1]:
                        self.assertEqual(
                            sessions[src.session][src.turn]["role"], "user"
                        )
                        self.assertEqual(tok.decode(tape.read(*src.span)), src.quote)
                        self.assertEqual(
                            tok.decode(tape.read(*src.header)), dates[src.session]
                        )

    def test_date_cannot_cross_subject_change(self):
        for text in (
            "I bought a kayak, but a guide arrived today.",
            "I bought a kayak, and my guide arrived today.",
            "I visited the lake and a colleague bought a kayak today.",
        ):
            self.assertIsNone(ask(*history((FIRST, [("user", text)])), Q, NOW))
        for text in ("I bought a kayak today.", "Today, I bought a kayak."):
            self.assertEqual(
                ask(*history((FIRST, [("user", text)])), Q, NOW)[0], "11 days"
            )
        may = "2024/05/12 (Sun) 14:00"
        self.assertEqual(
            ask(*history((may, [("user", "I bought a kayak on May 1.")])), Q, may)[0],
            "11 days",
        )

    def test_distractor_date_swap(self):
        # Move an eligible event in time, permute session order, and add
        # ambiguous dates. Verify the original session and quote too.
        for first, other, days in ((FIRST, LAST, "11 days"), (LAST, FIRST, "2 days")):
            for name in ("Ari", "Rey", "Morgan", "Alex"):
                for actor in ("assistant", "user"):
                    for pos in (0, 1):
                        rival = (
                            QUOTE
                            if actor == "assistant"
                            else f"I heard {name} bought a kayak today."
                        )
                        entries = [(other, [(actor, rival)])]
                        entries.insert(pos, (first, [("user", QUOTE)]))
                        text, (src,) = ask(*history(*entries), Q, NOW)
                        self.assertEqual(
                            (text, src.session, src.quote), (days, pos, QUOTE[:-1])
                        )
        self.assertIsNone(
            ask(*history((FIRST, [("user", QUOTE)]), (LAST, [("user", QUOTE)])), Q, NOW)
        )

    def test_pre_index_filter_does_not_inspect_excluded_text(self):
        a = [{"role": "user", "content": "I bought a kayak."}]
        b = [{"role": "user", "content": "I visited the lake."}]
        self.assertEqual(visible([LAST, FIRST, NOW], LAST), [0, 1])
        self.assertEqual(rank([a, None, b], [LAST, NOW, FIRST], Q, LAST), [0, 2])
        self.assertEqual(rank([a, a * 100, b], [LAST, NOW, FIRST], Q, LAST), [0, 2])
        self.assertEqual(rank([None], [NOW], Q, LAST), [])
        with self.assertRaises(ValueError):
            rank([a], [], Q, NOW)

    def test_saved_scope(self):
        record = json.loads((ROOT / "time-paired.json").read_bytes())
        for code, h in record["scripts"].items():
            self.assertEqual(digest(HERE / (code + ".py")), h)
        counts = record["totals"]
        self.assertEqual(counts["filtered_later_hits"], 0)
        self.assertEqual(counts["answerable"] - counts["required_later"], 429)
        self.assertEqual((counts["original5"], counts["original10"]), (415, 439))
        for k in (5, 10):
            self.assertEqual(
                counts[f"complete{k}"],
                counts[f"eligible_before{k}"]
                + counts[f"eligible_gained{k}"]
                - counts[f"eligible_lost{k}"],
            )


class RoutingTests(unittest.TestCase):
    def test_no_gold_inputs(self):
        self.assertEqual(choose("fallback", False, "unknown", False), "short")
        self.assertEqual(choose("fallback", False, "unknown", True), "unknown")
        self.assertEqual(choose("fallback", True, "answered", False), "unknown")
        self.assertEqual(choose("hold_retries", False, "answered", True), "withheld")
        self.assertEqual(
            choose("check_retries", False, "answered", True, [-1, 0]), "withheld"
        )
        self.assertEqual(
            choose("check_retries", False, "answered", True, [-1, 0.1]), "cited"
        )
        for scores in ([], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                choose("check_retries", False, "answered", True, scores)
        a = {"session": 1, "turn": 2, "span": [0, 4]}
        b = {**a, "span": [4, 8]}
        self.assertEqual(cited_scores([a, b], [2, 4], [b]), [4])
        for refs in ([b], [a, a]):
            with self.assertRaises(ValueError):
                cited_scores([a], [2], refs)

    def test_live_decision_and_cutoff(self):
        args = [
            None,
            None,
            None,
            [None] * 5,
            [FIRST] * 5,
            [None] * 5,
            list(range(5)),
            Q,
            LAST,
        ]
        with (
            patch("reader_trial.select", return_value=[]),
            patch("cited_reader.select", return_value=[]) as source,
            patch("focused_qa.short_answer") as first,
            patch("bounded_citations.read") as second,
        ):
            first.return_value = ("four", 5)
            second.return_value = {"status": "unknown", "retried": False}
            self.assertEqual(
                answer(*args, policy="fallback"),
                {"text": "four", "sources": [], "status": "short"},
            )
            first.return_value = ("...", 4)
            self.assertEqual(answer(*args)["status"], "invalid")
            args[4][3] = NOW
            source.reset_mock()
            with self.assertRaises(ValueError):
                answer(*args)
            source.assert_not_called()
            args[6] = [1, 2]
            self.assertEqual(answer(*args)["status"], "insufficient_history")

    def test_replay_and_counts(self):
        report = json.loads((ROOT / "reader-choices.json").read_bytes())
        saved = run(ROOT)
        self.assertEqual(saved["sha256"]["script"], report["sha256"]["script"])
        for k, v in saved["methods"].items():
            self.assertEqual(report["methods"][k], v)
        for group in ("methods", "no_later_excerpt"):
            for v in report[group].values():
                self.assertEqual(
                    v["missing_guesses"]
                    + sum(v[k]["missing"] for k in ("unknown", "withheld", "invalid")),
                    v["missing"],
                )
                self.assertEqual(
                    v["attempts"]
                    + sum(
                        v[k]["answerable"] for k in ("unknown", "withheld", "invalid")
                    ),
                    v["answerable"],
                )

    def test_synthetic_timeline(self):
        from time_stream import CUTOFFS, entry
        from time_swap import CASES

        primary = json.loads((ROOT / "time-stream.json").read_bytes())
        control = json.loads((ROOT / "time-swap.json").read_bytes())
        for report in (primary, control):
            for code, h in report["scripts"].items():
                self.assertEqual(digest(HERE / (code + ".py")), h)
        for k in ("reader", "tokenizer"):
            self.assertEqual(primary["sha256"][k], control["sha256"][k])
        self.assertEqual(
            (primary["tokens"], primary["sessions"], primary["partial_tail"]),
            (4194304, 30152, 128),
        )
        self.assertEqual(len(primary["results"]), 6)
        for i, r in enumerate(primary["results"]):
            self.assertEqual(r["date"], CUTOFFS[i // 2])
            self.assertTrue(r["correct"])
            self.assertTrue(all(entry(j)[0] <= r["date"] for j in r["hits"]))
            self.assertTrue(set(r["sources"]) <= set(r["hits"]))
            if i < 2:
                self.assertEqual((r["status"], r["sources"]), ("unknown", []))
            else:
                self.assertIn((31, 8191, 16381, 24571)[i - 2], r["sources"])
                self.assertEqual(r["status"], "cited")
        self.assertEqual(len(control["cases"]), 8)
        for a, b in zip(control["cases"][::2], control["cases"][1::2], strict=True):
            self.assertEqual(
                (a["hits"], a["reverse"], a["question"]),
                (b["hits"], b["reverse"], b["question"]),
            )
            self.assertEqual((a["swap"], b["swap"]), (False, True))
            for idx, row in enumerate((b, a)):
                self.assertEqual(row["target"], idx)
                self.assertEqual(row["prediction"], CASES[row["question"]][idx + 1])
                self.assertIn(idx, row["sources"])
