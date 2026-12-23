"""Invariants for both memory paths. CHECK_MODEL=1 enables local MLX tests."""

import json
import os
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

import check_seek
from check_seek import different, step
from cone import DIGITS, GROUP, PAGE, VOCAB, Tape, carry, seek, window
from experiment import encode
from native import BYTES_PER_POSITION, LAYERS, SINK, State, load_model
from pages import (
    CAP,
    META,
    PAGES,
    STEP,
    TAIL,
    WIDTH,
    Page,
    PagedStream,
    Reader,
    candidates,
    choose,
    rank,
)


class TapeTests(unittest.TestCase):
    def test_mixed_pages_and_arbitrary_slices(self):
        rng = np.random.default_rng(4055)
        raw = rng.integers(0, VOCAB, PAGE, dtype=np.uint32)
        ids = np.r_[raw, np.zeros(PAGE, dtype=np.uint32), raw[: GROUP + 9]]
        packed = Tape.build(np.array_split(ids, 23))
        tape = Tape(packed.data)
        self.assertEqual(tape.size, len(ids))
        self.assertLessEqual(
            len(tape.data), 12 + 3 * 13 + (2 * PAGE // GROUP + 2) * DIGITS
        )
        np.testing.assert_array_equal(tape.read(0, tape.size), ids)
        for start in (0, PAGE - 1, PAGE, 2 * PAGE - 7, tape.size):
            end = min(tape.size, start + 31)
            np.testing.assert_array_equal(tape.read(start, end), ids[start:end])
        with self.assertRaises(IndexError):
            tape.read(0, tape.size + 1)

    def test_cross_page_exact_search_with_overlaps(self):
        ids = np.zeros(PAGE + 12, dtype=np.uint32)
        ids[PAGE - 2 : PAGE + 3] = VOCAB - 1
        tape = Tape.build([ids])
        self.assertEqual(list(tape.find([VOCAB - 1] * 3)), [PAGE - 2, PAGE - 1, PAGE])
        self.assertEqual(list(tape.find([0, VOCAB - 1])), [PAGE - 3])
        self.assertEqual(list(tape.find([1])), [])
        with self.assertRaises(ValueError):
            list(tape.find([]))

    def test_corruption_and_truncation(self):
        tape = Tape.build([[VOCAB - 1, 0, 32]])
        with self.assertRaises(ValueError):
            Tape(tape.data[:-1])
        # Flip the stored checksum, leaving the payload unchanged.
        broken = bytearray(tape.data)
        broken[20] ^= 1
        with self.assertRaises(ValueError):
            Tape(bytes(broken)).read(0, 3)

    def test_out_of_range_ids(self):
        for bad in ([-1], [VOCAB], [1.5], [[42]], []):
            with self.assertRaises(ValueError):
                Tape.build([bad])

    def test_adversarial_encoding_bound(self):
        ids = np.random.default_rng(71).integers(0, VOCAB, PAGE, dtype=np.uint32)
        ids[0], ids[-1] = 0, VOCAB - 1
        tape = Tape.build([ids])
        self.assertEqual(len(tape.data), 12 + 13 + PAGE // GROUP * DIGITS)
        np.testing.assert_array_equal(tape.read(0, PAGE), ids)


class PageTests(unittest.TestCase):
    def test_boundary_carry(self):
        # The fragment crosses a 64-token step.
        marks = bytes(61) + bytes([1]) * 7 + bytes(60)
        self.assertFalse(list(candidates(marks[:64], 0, 0, False)))
        self.assertEqual(
            list(candidates(marks[64 - TAIL :], 64 - TAIL, 64, False)), [(51, 14)]
        )

    def test_overlap_and_ties(self):
        self.assertEqual(choose({5: 8}, [(9, 7), (25, 9)]), {5: 8, 25: 9})
        selected = choose({}, [(i * WIDTH, 1) for i in range(PAGES + 1)])
        self.assertEqual(len(selected), PAGES)
        self.assertNotIn(0, selected)
        self.assertIn(PAGES * WIDTH, selected)

    def test_idf_and_recency(self):
        sim = np.zeros((4, WIDTH, 3))
        sim[:, 0, 0] = 1
        sim[0, 3, 1] = 0.99
        sim[2:, 4, 2] = 1
        self.assertEqual(rank(sim), [0, 3, 2, 1])

    def test_storage_and_read_limit(self):
        x = mx.random.normal((1, 2, WIDTH, 128)).astype(mx.bfloat16)
        state = State(((x, x),) * LAYERS, WIDTH)
        page = Page.pack(state, 0)
        self.assertEqual(page.nbytes, WIDTH * 9856)
        self.assertEqual(page.unpack().shape, (2 * LAYERS, 1, 2, WIDTH, 128))
        self.assertTrue(
            mx.array_equal(
                page.values(), page.unpack()[1, 0].transpose(1, 0, 2).reshape(WIDTH, -1)
            ).item()
        )
        size = (STEP + SINK + TAIL) * BYTES_PER_POSITION + PAGES * page.nbytes + META
        self.assertLessEqual(size, CAP)
        self.assertEqual(size, 6974856)
        r = Reader(state.gather(np.arange(SINK)), (page,) * PAGES)
        self.assertEqual([f.name for f in fields(r)], ["sinks", "pages"])
        self.assertEqual([f.name for f in fields(page)], ["arrays"])
        with self.assertRaises(ValueError):
            r.answer(None, None, [1] * 100)


@unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires the base checkpoint")
class SeekTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.tok = load_model()

    def test_sequential_equals_seek(self):
        # Every block is different and the reference uses the ordinary forward.
        ids = np.random.default_rng(7791).integers(
            0, VOCAB, size=40 * STEP, dtype="<u4"
        )
        tape = Tape.build([ids])
        state = State()
        for i, chunk in enumerate(ids.reshape(-1, STEP)):
            expected = step(self.model, state, chunk)
            state = carry(expected[1])
            if i in (0, LAYERS + 1, 39):
                actual = seek(self.model, tape, i)
                self.assertFalse(any(different(actual, expected)))
        boundary = 39 * STEP
        selected = window(self.model, tape, boundary - TAIL, boundary + 1)
        target = expected[1].gather(np.arange(SINK + TAIL + 1))
        for pair1, pair2 in zip(selected.kv, target.kv, strict=True):
            for x, y in zip(pair1, pair2, strict=True):
                self.assertTrue(
                    mx.array_equal(x.view(mx.uint16), y.view(mx.uint16)).item()
                )

    def test_finite_receptive_field(self):
        ids = np.random.default_rng(9921).integers(
            0, VOCAB, size=34 * STEP, dtype="<u4"
        )
        other = ids.copy()
        other[STEP : 5 * STEP] = 42
        a = seek(self.model, Tape.build([ids]), 33)
        b = seek(self.model, Tape.build([other]), 33)
        self.assertFalse(any(different(a, b)))

    def test_resume_rebuilds_carry_before_continuing(self):
        n = 4096
        ids = np.random.default_rng(2279).integers(0, VOCAB, n, dtype="<u4")
        tape = Tape.build([ids])
        identity = {"tokens": n, "fixture": "random-2279"}
        save = check_seek.save_progress

        def interrupt(path, data):
            save(path, data)
            raise InterruptedError

        # Use short progress intervals so the test exercises a real interruption
        # and restart, without processing two full 65K pages.
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(check_seek, "PAGE", n // 2),
        ):
            path = Path(temp) / "test.progress.json"
            with (
                patch.object(check_seek, "save_progress", side_effect=interrupt),
                self.assertRaises(InterruptedError),
            ):
                check_seek.audit(self.model, tape, n, path, identity)
            first = json.loads(path.read_text())
            self.assertEqual(first["done"], n // 2)
            with self.assertRaisesRegex(ValueError, "different run"):
                check_seek.audit(
                    self.model, tape, n, path, {"tokens": n, "fixture": "different"}
                )
            save(path, {**first, "carry_sha256": "0" * 64})
            with self.assertRaisesRegex(ValueError, "digest"):
                check_seek.audit(self.model, tape, n, path, identity)
            save(path, first)
            result = check_seek.audit(self.model, tape, n, path, identity)
            self.assertEqual(result["resumed_at"], [n // 2])
            self.assertEqual(result["checks"][: len(first["checks"])], first["checks"])
            self.assertEqual(result["checks"][-1]["block"], n // STEP - 1)
            finished = json.loads(path.read_text())
            self.assertEqual(finished["done"], n)
            state = State()
            for chunk in ids.reshape(-1, STEP):
                state = carry(step(self.model, state, chunk)[1])
            self.assertEqual(finished["carry_sha256"], check_seek.state_digest(state))

    def test_query_requires_no_stream_object(self):
        tok = self.tok
        ids = encode(
            tok,
            "Some opening line goes here.\nThe container for April is 224611.\nOther notes from the first shipment follow here.\nThe container for June is 376421.\n",
        )
        ids += encode(tok, " end") * (2 * STEP - len(ids))
        stream = PagedStream(self.model, tok)
        stream.push(ids[:STEP])
        stream.push(ids[STEP:], final=True)
        reader = stream.seal()
        del stream, ids
        self.assertEqual(len(reader.pages), 2)
        q1 = encode(tok, "Where is the container for April?")
        q2 = encode(tok, "Where is the container for June?")
        self.assertEqual(reader.route(self.model, tok, q1)[0], 0)
        self.assertEqual(reader.route(self.model, tok, q2)[0], 1)
