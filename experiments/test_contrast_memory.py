"""CPU fixtures and integrity checks for the anonymized retrieval comparison."""

import json
import unittest
from pathlib import Path

from contrast_memory import ContrastIndex, build, concepts
from coverage_union import fill


class SpeakerRanking(unittest.TestCase):
    def test_different_speakers_identical_words(self):
        sessions = [
            [(False, "red ceramic vase"), (True, "desk lamp")],
            [(True, "red ceramic vase"), (False, "desk lamp")],
        ]
        ranks = ContrastIndex(build(sessions)).rank("What color were my ceramic vases?")
        self.assertEqual(ranks["stems"].tolist(), [0, 1])
        self.assertEqual(ranks["turn"].tolist(), [0, 1])
        self.assertEqual(ranks["speaker"].tolist(), [1, 0])

    def test_prefer_one_supporting_turn(self):
        sessions = [
            [(False, "amber robe"), (False, "black bowl")],
            [(False, "amber bowl"), (False, "black robe")],
        ]
        ranks = ContrastIndex(build(sessions)).rank("amber bowl")
        self.assertEqual(ranks["stems"].tolist(), [0, 1])
        self.assertEqual(ranks["turn"].tolist(), [1, 0])
        self.assertEqual(ranks["speaker"].tolist(), [1, 0])

    def test_scope_recomputes_lengths_and_frequencies(self):
        sessions = [
            [(True, "lettuce shipments " * 25)],
            [],
            [(False, "carrot")],
            [(True, "carrots"), (False, "lettuce")],
            [(False, "lettuce")],
        ]
        full = ContrastIndex(build(sessions))
        sliced = ContrastIndex(build(sessions[1:4]))
        for query in ("lettuce carrot", "a word never found", "which of the"):
            scoped = full.rank(query, 1, 4)
            for method, order in sliced.rank(query).items():
                self.assertEqual(scoped[method].tolist(), (order + 1).tolist())
        self.assertEqual(full.rank("anything", 1, 2)["turn"].tolist(), [1])
        for bounds in ((0, 0), (-1, 4), (2, 1), (1, 6)):
            with self.assertRaises(ValueError):
                full.rank("carrot", *bounds)

    def test_suffixes_checksum_and_empty_input(self):
        self.assertEqual(
            list(concepts("the stories and boxes")), list(concepts("story box"))
        )
        with self.assertRaises(ValueError):
            build([])
        data = build([[(True, "blue")]])
        for damaged in (data[:-1], bytes([data[0] ^ 1]) + data[1:], b""):
            with self.assertRaises(ValueError):
                ContrastIndex(damaged)


class Results(unittest.TestCase):
    def test_preserve_primary_and_restrict_scope(self):
        self.assertEqual(fill([3, 2], [2, 4, 3, 1], 1, 5, 3), [3, 2, 4])
        for top, backup in (
            ([3, 3], [1, 2, 3, 4]),
            ([2], [1, 2, 5, 3]),
            ([0], [1, 2, 3, 4]),
        ):
            with self.assertRaises(ValueError):
                fill(top, backup, 1, 5, 3)

    def test_combination_counts(self):
        root = Path(__file__).resolve().parents[1] / "runs/research"
        cpu = json.loads((root / "contrast-cpu.json").read_bytes())
        both = json.loads((root / "coverage.json").read_bytes())
        self.assertEqual(both["reference_sha256"], cpu["input_sha256"]["reranked"])
        for split in ("all", "held_out"):
            result = both[split]
            for key in ("speaker", "reranked"):
                self.assertEqual(result[key], cpu[split]["own"]["complete"][key][-1])
            self.assertEqual(
                result["combined"],
                result["reranked"] + result["gained"] - result["lost"],
            )
        self.assertEqual(
            len(both["changes"]), both["all"]["lost"] + both["all"]["gained"]
        )

    def test_baselines_folds_and_counts(self):
        root = Path(__file__).resolve().parents[1] / "runs"
        measured = json.loads((root / "research/contrast-cpu.json").read_bytes())
        original = json.loads((root / "dev/longmemeval.json").read_bytes())
        reranked = json.loads((root / "overnight/public-qa.json").read_bytes())
        self.assertEqual(measured["input_sha256"]["dataset"], original["data_sha256"])
        self.assertEqual(measured["verified_bm25_ranks"], 940)
        self.assertEqual(measured["k"], [1, 5, 10])
        self.assertEqual(len(measured["archives"]), 13)
        for row, old in zip(measured["archives"], original["archives"], strict=True):
            self.assertEqual(row["sessions"], old["sessions"])
            self.assertEqual(row["archive_bytes"], old["archive_bytes"])
            self.assertGreater(row["index_bytes"], 0)
        for scope, name in (("own", "original"), ("mixed", "pooled")):
            full = measured["all"][scope]
            scores = full["complete"]
            self.assertEqual(full["n"], 470)
            for method, result in original["summary"]["all"][name].items():
                self.assertEqual(scores[method], result)
            self.assertEqual(
                scores["reranked"], reranked["summary"]["all"]["fused"][scope]
            )
            for method, values in scores.items():
                totals = [
                    sum(
                        measured[fold][scope]["complete"][method][i]
                        for fold in ("development", "held_out")
                    )
                    for i in range(3)
                ]
                self.assertEqual(values, totals)
                self.assertEqual(values, sorted(values))
            for base, pair in full["top5_pairs"].items():
                self.assertEqual(
                    scores["speaker"][1] - scores[base][1],
                    pair["gained"] - pair["lost"],
                )
            for method in ("speaker", "bm25", "hybrid", "reranked"):
                self.assertEqual(
                    scores[method][1],
                    sum(
                        row[scope][method] for row in measured["top5_by_type"].values()
                    ),
                )
