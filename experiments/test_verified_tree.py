"""The previous completion proposes tokens but has no authority over answers."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from verified_tree import BYTES_PER_POSITION, accept, propose, suggestions


class TreeTests(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(suggestions([2] * 4), [(), (2,), (2, 2), (2, 2, 2)])
        paths = suggestions([4, 1, 2, 3])
        self.assertEqual(len(set(paths)), 13)
        self.assertIn((2, 3, 4), paths)
        for i, p in enumerate(paths[1:], 1):
            self.assertIn(p[:-1], paths[:i])
        for bad in ([], [1, 2, 3], [1, 2, 3, -1], [1, 2, 3, True]):
            with self.assertRaises(ValueError):
                suggestions(bad)

    def test_first_mismatch(self):
        for seq, expected in [
            ([18], ()),
            ([2, 2], (2,)),
            ([3, 4, 8], (3, 4)),
            ([4, 1, 2, 99], (4, 1, 2)),
        ]:
            seen = []

            def score(path, seen=seen, seq=seq):
                seen.append(path)
                return {"token": seq[len(path)]}

            answers, leaf = accept(suggestions([1, 2, 3, 4]), score)
            self.assertEqual(leaf, expected)
            self.assertEqual([a["token"] for a in answers], seq)
            self.assertEqual(seen, [tuple(seq[:n]) for n in range(len(seq))])
        with self.assertRaises(ValueError):
            accept([], score)

    def test_only_verified_prediction_is_fed_back(self):
        a = SimpleNamespace(size=100, packed_read=0, packed_bytes=70, bytes_read=0)

        def scan():
            a.packed_read += a.packed_bytes
            a.bytes_read += a.size * BYTES_PER_POSITION

        def tree(path, output, view, space, paths, inputs):
            scan()
            rows = {}
            for i, seq in [(1, [1, 2, 3, 77]), (2, [3, 9])]:
                rows[i], _ = accept(paths, lambda p, seq=seq: {"token": seq[len(p)]})
            return rows, {1: "finished", 2: "unfinished"}

        def step(path, output, view, caches, tokens, scratch):
            scan()
            self.assertEqual(caches, ["unfinished"])
            self.assertEqual(tokens, [[9 if a.packed_read == 140 else 10]])
            return [{"token": tokens[0][0] + 1}]

        with (
            patch("verified_tree.tree_step", tree),
            patch("verified_tree.split_step", step),
        ):
            actual, stats = propose(
                None, None, a, None, [1, 2, 3, 4], {2: [15], 1: [16]}
            )
        self.assertEqual(stats["passes"], 3)
        self.assertEqual(stats["packed_bytes"], 210)
        self.assertEqual(stats["accepted_proposals"], {1: 3, 2: 1})
        self.assertEqual(
            [[p["token"] for p in r["scores"]] for r in actual],
            [[1, 2, 3, 77], [3, 9, 10, 11]],
        )


class TraceTests(unittest.TestCase):
    def test_slowest_request_determines_reads(self):
        from proposal_coverage import coverage

        trace = {
            "identity": {"tokens": 16},
            "after_all_tokens": True,
            "branches": [
                {"prefix": 16, "question": i, "scores": [{"token": x} for x in seq]}
                for i, seq in enumerate(([1, 2, 3, 4], [2, 3, 4, 5], [4, 1, 9, 4]))
            ],
        }
        stats = coverage(trace)
        self.assertEqual(stats["accepted"], [3, 2])
        self.assertEqual(stats["scans_individually"], [1, 2])
        self.assertEqual(stats["scans_shared"], 2)
        self.assertEqual(stats["scans_including_first_request"], 6)
        trace["verification"] = {"passes": 1, "accepted_proposals": {"1": 3, "2": 2}}
        with self.assertRaises(ValueError):
            coverage(trace)
