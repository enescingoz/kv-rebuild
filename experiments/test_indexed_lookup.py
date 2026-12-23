"""CPU-only invariants for an optional exact-key accelerator."""

import json
import os
import random
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

import readback as r
from cone import PAGE, VOCAB, Tape
from indexed_lookup import SEED, OffsetIndex, sample_info


class OffsetTests(unittest.TestCase):
    def test_offsets_duplicates_overlaps_and_page_edges(self):
        ids = np.zeros(PAGE * 2 + 2, dtype="<u4")
        ids[:3] = 9
        ids[PAGE - 1 : PAGE + 3] = 9
        ids[-3:] = 9
        tape = Tape.build([ids])
        data = OffsetIndex(tape, [9, 9], 3).data
        index = OffsetIndex(tape, [9, 9], 3, data)
        for key in ([9, 9, 9], [9, 9, 8], [9, 9, 0]):
            self.assertEqual(list(index.find(key)), list(tape.find(key)))
        self.assertEqual(list(index.find([9, 9, 9])), [0, PAGE - 1, PAGE, 2 * PAGE - 1])

    def test_candidates_must_match_all_tokens(self):
        tape = Tape.build([[4, 2, 4, 3, 4, 2]])
        # Force every key to collide without touching the tape checksum.
        with patch("indexed_lookup.zlib", **{"crc32.return_value": 0xFFFFFFFF}):
            index = OffsetIndex(tape, [4], 2)
            self.assertEqual(list(index.find([4, 2])), [0, 4])
            self.assertEqual(list(index.find([4, 1])), [])

    def test_wrong_tape_schema_and_corruption(self):
        tape = Tape.build([[1, 2]])
        data = OffsetIndex(tape, [1], 2).data
        with self.assertRaises(ValueError):
            OffsetIndex(Tape.build([[1, 3]]), [1], 2, data)
        with self.assertRaises(ValueError):
            OffsetIndex(tape, [2], 2, data)
        with self.assertRaises(ValueError):
            OffsetIndex(tape, [1], 1, data)
        for broken in (data[:-1], data[:-33] + bytes([data[-33] ^ 1]) + data[-32:]):
            with self.assertRaises(ValueError):
                OffsetIndex(tape, [1], 2, broken)

    def test_query_scope_and_empty_index(self):
        tape = Tape.build([[6, 7]])
        index = OffsetIndex(tape, [6], 3)
        self.assertEqual(list(index.find([6, 7, 8])), [])
        for bad in ([7, 8, 9], [6, 7, VOCAB], [6, 7, -1], [6, 7, 3.5], [6, 7], []):
            with self.assertRaises(ValueError):
                list(index.find(bad))
        self.assertEqual(list(OffsetIndex(tape, [7], 1).find([7])), [1])

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires the Qwen tokenizer")
    def test_sample_matches_recorded_digest(self):
        path = Path(__file__).resolve().parents[1] / "runs/dev/indexed.json"
        run = json.loads(path.read_text())
        tok = Tokenizer.from_file(str(r.DEFAULT_MODEL / "tokenizer.json"))
        jobs = list(r.questions(tok, SEED, run["tokens"]))
        chosen = random.Random(int(run["tape_sha256"], 16)).sample(jobs, 1024)
        self.assertEqual(len({job[2] for job in chosen}), len(chosen))
        self.assertEqual(sample_info(chosen), run["sample"])
        self.assertEqual(run["sample"]["published_overlap"], [])
        self.assertEqual(run["retrieval"]["asked"], len(chosen))
