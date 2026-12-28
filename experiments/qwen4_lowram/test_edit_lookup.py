"""Causal proposals, bounded lookup and greedy target corrections."""

import unittest
from types import SimpleNamespace

from .edit_lookup import PIECES, EditLookup, substitutions


class LookupTest(unittest.TestCase):
    enc = SimpleNamespace(
        encode_ordinary=lambda t: list(map(ord, t)),
        decode=lambda ids: "".join(map(chr, ids)),
    )

    def test_prompt_only_and_ambiguity(self):
        draft = EditLookup(self.enc, "aaabbaaaccc")
        self.assertEqual(draft.draft([], 4), [])
        self.assertEqual(draft.draft([ord("a")], 4), [])
        self.assertEqual(
            self.enc.decode(draft.draft(self.enc.encode_ordinary("aaa"), 2)), "cc"
        )
        self.assertEqual(draft.draft([ord("z")], 7), [])
        self.assertEqual(draft.draft([ord("a")], 0), [])

    def test_only_confirmed_renames(self):
        source = "store.load(old_name, 42)\nreturn store[old_name]"
        output = "store.load(fresh_id, 42)\nreturn store["
        self.assertEqual(
            substitutions(
                PIECES.findall(source), PIECES.findall("store.load(fresh_id")
            ),
            {},
        )
        self.assertEqual(
            substitutions(PIECES.findall(source), PIECES.findall(output)),
            {"old_name": "fresh_id"},
        )
        draft = EditLookup(self.enc, source)
        first = self.enc.encode_ordinary("store.load(fresh_id, ")
        draft.draft(first, 7)
        self.assertEqual(draft.changes, {"old_name": "fresh_id"})
        self.assertEqual(
            self.enc.decode(draft.draft(self.enc.encode_ordinary(output), 7)), "fresh_i"
        )
        plain = EditLookup(self.enc, source, learn=False)
        self.assertEqual(
            self.enc.decode(plain.draft(self.enc.encode_ordinary(output), 7)), "old_nam"
        )

    def test_bounded(self):
        draft = EditLookup(self.enc, "x" * 1_000_000 + "abcd")
        self.assertEqual(len(draft.tokens), 16384)
        self.assertFalse(draft.source)
        self.assertEqual(draft.draft([ord("c")], 7), [ord("d")])

    def test_stop_and_mismatch(self):
        from .corpus import STOP
        from .rounds import block_acceptance

        for width in range(1, 9):
            tokens = list(range(width))
            self.assertEqual(block_acceptance(tokens, tokens[:-1]), width)
            for i in range(width - 1):
                broken = tokens[:-1]
                broken[i] += 17
                self.assertEqual(block_acceptance(tokens, broken), i + 1)
                for stop in STOP:
                    eos = list(tokens)
                    eos[i] = stop
                    self.assertEqual(block_acceptance(eos, eos[:-1]), i + 1)
        for n, m in [(0, 0), (1, 1), (9, 8)]:
            with self.assertRaises(ValueError):
                block_acceptance([1] * n, [1] * m)


class SavedEditTest(unittest.TestCase):
    def test_coverage_and_ablation(self):
        from collections import Counter

        from .edit_report import read

        runs = read()
        self.assertEqual(len(runs), 7)
        self.assertEqual(sum(len(r) for r in runs.values()), 26)
        self.assertEqual(sum(r[0]["predictions"] for r in runs.values()), 3680)
        for n, task in runs:
            rows = runs[n, task]
            count = Counter(x["method"] for x in rows)
            repeats = 3 if n == 0 and task in ("rename", "validation") else 1
            self.assertEqual(count["serial"], repeats)
            self.assertEqual(count["edit"], repeats)
            if n:
                baseline, candidate = (
                    next(x for x in rows if x["method"] == m)
                    for m in ("serial", "edit")
                )
                self.assertLess(
                    candidate["decode_kv_bytes"], baseline["decode_kv_bytes"]
                )
                self.assertLess(
                    candidate["decode_expert_bytes"], baseline["decode_expert_bytes"]
                )
        rows = runs[0, "rename"]
        self.assertEqual(
            {r["method"]: sum(r["commits_by_length"]) for r in rows},
            {"serial": 484, "lookup": 93, "edit": 63, "mtp": 242},
        )
        measured = [x for r in runs.values() for x in r if "process_write_bytes" in x]
        self.assertEqual(len(measured), 5)
        self.assertTrue(all(x["process_write_bytes"] == 0 for x in measured))

    def test_changes_rejected(self):
        from .edit_report import audit, read

        rows = read()[524288, "rename"]
        for key in (
            "cache_sha256",
            "prediction_sha256",
            "prefix_sha256",
            "input_sha256",
            "tokens_sha256",
            "text_sha256",
            "prompt_sha256",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit([rows[0], {**rows[-1], key: "a" * 64}])
        for key, value in (
            ("predictions", 3),
            ("process_read_bytes", -1),
            ("logical_writes", 1),
            ("decode_tok_s", 2.0),
            ("decode_expert_bytes", 0),
            ("decode_kv_bytes", 0),
            ("wall_seconds", -10),
            ("commits_by_length", [1] * 8),
            ("evaluated", 0),
            ("peak_bytes", -1),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit([rows[0], {**rows[-1], key: value}])
        with self.assertRaises(ValueError):
            audit([rows[0]])


class ReuseTest(unittest.TestCase):
    def test_same_work_with_and_without_kv_slots(self):
        from .edit_report import read_reuse

        groups = read_reuse()
        for case, hits, requested in (
            ("rename", 568282, 792085),
            ("validation", 740912, 1011729),
        ):
            for slots in (0, 6144):
                for row in groups[case, slots]:
                    self.assertEqual(row["decode_kv_bytes"], requested * 8192)
                    self.assertEqual(
                        row["kv_reused_bytes"], (hits if slots else 0) * 8192
                    )

    def test_incomplete_or_inconsistent_reuse_rejected(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from .edit_report import REUSE, read_reuse, validate

        rows = json.loads(REUSE.read_bytes())
        i = next(i for i, r in enumerate(rows) if r["kv_slots"])
        r = rows[i]
        for k, v in (
            ("kv_reused_bytes", 1),
            ("kv_reused_bytes", -8192),
            ("kv_reused_bytes", r["decode_kv_bytes"] + 8192),
            ("kv_slots", 0),
            ("kv_slots", 65536),
            ("tile", 7),
        ):
            with self.subTest(key=k), self.assertRaises(ValueError):
                validate({**r, k: v})
        with self.assertRaises(ValueError):
            validate({k: v for k, v in r.items() if k != "tile"})
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "copy.json"
            for change in (
                {"tile": 0},
                {"kv_reused_bytes": 8192},
                {"decode_kv_bytes": r["decode_kv_bytes"] + 8192},
                {"prediction_sha256": "a" * 64},
                {"cache_sha256": "b" * 64},
            ):
                altered = rows.copy()
                altered[i] = {**r, **change}
                file.write_text(json.dumps(altered))
                with self.assertRaises(ValueError):
                    read_reuse(file)
