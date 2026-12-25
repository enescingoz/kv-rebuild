"""Check user history boundaries and local resume with and without model weights."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from cone import Tape
from conversation_rewind import branch, reference, reread
from native import load_model
from rewind import History, resume_conversation, resume_session


class ScopedResume(unittest.TestCase):
    def test_relative_positions_and_history_boundaries(self):
        tape = Tape.build([np.arange(600)])
        spans = [(0, 59), (59, 300), (300, 439), (439, 600)]
        with patch(
            "rewind.rewind", side_effect=lambda model, history, end: (history, end)
        ):
            h, end = resume_session(None, tape, spans, 1, 3, 0)
            self.assertEqual(h.size, 380)
            self.assertEqual(end, 241)
            np.testing.assert_array_equal(h.read(0, 4), [59, 60, 61, 62])
            self.assertEqual(h.read(379, 380)[0], 438)
            self.assertEqual(resume_session(None, tape, spans, 1, 3, 1)[1], 380)
            for start, stop in [(-1, 4), (1, 381), (80, 30)]:
                with self.assertRaises(ValueError):
                    h.read(start, stop)
            for lo, hi, which in [
                (0, 0, 0),
                (-1, 2, 0),
                (1, 3, -1),
                (1, 3, 2),
                (1, 5, 0),
            ]:
                with self.assertRaises(ValueError):
                    resume_session(None, tape, spans, lo, hi, which)
            with self.assertRaises(ValueError):
                History(tape, 0, 601)

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires Qwen weights")
    def test_replacing_neighbors_cannot_change_a_branch(self):
        model, _ = load_model()
        sample = np.random.default_rng(324).integers(0, 10000, size=2107, dtype="<u4")
        spans = [(0, 21), (21, 2031), (2031, 2128), (2128, 2140)]
        results = []
        for t in (33, 77):
            tape = Tape.build([[t] * 21, sample[:2010], [t] * 109])
            state = resume_session(model, tape, spans, 1, 3, 0)
            results.append(branch(model, state, [101, 17], 2))
        h = History(tape, 21, 2128)
        self.assertEqual(results[0], results[1])
        self.assertEqual(
            results[0], branch(model, reference(model, h, 2010), [101, 17], 2)
        )
        self.assertEqual(state.cache.size, reread(model, h, 2010).cache.size)

    def test_live_retrieval_must_honor_the_supplied_scope(self):
        tape = Tape.build([np.arange(600)])
        index = SimpleNamespace(
            spans=np.array([(0, 58), (58, 300), (300, 592), (592, 600)], dtype="<u4")
        )
        search = Mock(return_value=({"own": {"fused": [2, 1]}}, {}))
        reader = SimpleNamespace(index=index, tape=tape, search=search)
        with patch("rewind.rewind", side_effect=lambda model, h, end: (h.start, end)):
            hit = resume_conversation(None, reader, "who?", 1, 3)
            search.assert_called_once_with("who?", {"own": (1, 3)})
            self.assertEqual(hit.session, 1)
            self.assertEqual(hit.cursor, (58, 534))
            for wrong in ([], [0], [3]):
                search.return_value = ({"own": {"fused": wrong}}, {})
                with self.assertRaises(ValueError):
                    resume_conversation(None, reader, "who?", 1, 3)
            with self.assertRaises(ValueError):
                resume_conversation(None, reader, " ", 1, 3)
