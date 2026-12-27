"""Segment boundaries, private tails, dictionary checks and streamed hand-off."""

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from dense_reference import raw
from dictionary_attention import FirstLayerRound, FirstLayerTable
from experiment import encode
from fused_metal import pair_attention
from grouped_metal import check_backend
from kv_rebuild import Session
from native import DEFAULT_MODEL
from segment_metal import TILE, feed, feed_tiles
from segment_verify import SegmentReader, SegmentRing
from staged_dense import decoder, head


class RoundTests(unittest.TestCase):
    def test_require_identical_query_and_both_private_suffixes(self):
        checked = SimpleNamespace(checked={0, 1})
        calls = []

        def compute(q, kv):
            calls.append(kv[0].shape[2])
            return mx.full(q.shape, len(calls), dtype=mx.bfloat16)

        checked.attend = compute
        q = mx.ones((1, 12, 128), mx.bfloat16)
        k = mx.ones((1, 2, 3, 128), mx.bfloat16)
        v = -k
        round_ = FirstLayerRound(checked)
        round_.draft(q, (k, v))
        queries = mx.concatenate([q, -q, q, q, q])
        keys = mx.concatenate([k, k, -k, k, k])
        values = mx.concatenate([v, v, v, -v, v])
        y = round_.verify(queries, (keys, values), [3, 3, 3, 3, 2])
        self.assertEqual(y[:, 0, 0].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(round_.hits, 1)
        self.assertEqual(calls, [3, 3, 3, 3, 2])
        with self.assertRaises(RuntimeError):
            round_.verify(q, (k, v), [3])
        with self.assertRaises(RuntimeError):
            round_.draft(q, (k, v))

    def test_reject_invalidated_table_and_padding(self):
        table = SimpleNamespace(checked={0}, attend=lambda q, tail: q)
        with self.assertRaises(ValueError):
            FirstLayerRound(table)
        table.checked.add(1)
        round_ = FirstLayerRound(table)
        q = mx.ones((1, 12, 128), mx.bfloat16)
        k = mx.zeros((1, 2, 3, 128), mx.bfloat16)
        round_.draft(q, (k, k))
        with self.assertRaises(ValueError):
            round_.verify(q, (k, k), [4])
        table.checked.clear()
        with self.assertRaises(RuntimeError):
            round_.verify(q, (k, k), [3])

    def test_count_only_disk_layers_actually_streamed(self):
        # Real packed layer lengths vary. Never infer their size from a ratio.
        meta = {
            key: {"bytes": length}
            for key, length in zip(
                ("0k", "0v", "1k", "1v"), (11, 13, 17, 19), strict=True
            )
        }
        reader = object.__new__(SegmentReader)
        reader.archive = SimpleNamespace(
            size=8192, packed_bytes=10001, segments=[{"layers": [meta]}] * 2
        )
        reader.table_verify = True
        self.assertEqual(reader._expected_reads(0), (8192 * 28672, 10001))
        self.assertEqual(
            reader._expected_reads(3), (8192 * (4 * 28672 - 3 * 1024), 40004 - 3 * 120)
        )
        reader.table_verify = False
        self.assertEqual(reader._expected_reads(3), (4 * 8192 * 28672, 40004))


class RingTests(unittest.TestCase):
    def test_truncated_file_and_wrong_order(self):
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(2) as pool:
            root = Path(folder)
            for name in ("k", "v"):
                (root / f"00.{name}.bf16").write_bytes(bytes(1024))
            archive = SimpleNamespace(size=4096, root=root, bytes_read=0)
            ring = SegmentRing(archive, pool, SimpleNamespace(attend=None), 2)
            try:
                with self.assertRaises(ValueError):
                    ring.set_tile_rows(65537)
                ring.set_tile_rows(65536)
                ring.prime(archive, 4096)
                with self.assertRaises(RuntimeError):
                    ring.set_tile_rows(16384)
                with self.assertRaises(RuntimeError):
                    ring.prime(archive, 4096)
                with self.assertRaises(ValueError):
                    ring._borrow(0, 1, 0)
                with self.assertRaises(ValueError):
                    ring._borrow(0, 0, 0)
            finally:
                ring.close()
            self.assertEqual(archive.bytes_read, 0)
            self.assertFalse(ring.pending)

    def test_bad_segment_geometry(self):
        for sizes in ((201, 201), (65536, 32768)):
            data = SimpleNamespace(
                size=sum(sizes), segments=[{"rows": n} for n in sizes]
            )
            with self.assertRaises(ValueError):
                SegmentRing(data, None, None, 2)


class SegmentArithmetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            check_backend()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_exact_carry_to_unaligned_final_piece(self):
        rng = np.random.default_rng(21127)

        def samples(*shape):
            return mx.array(rng.normal(size=shape).astype(np.float32)).astype(
                mx.bfloat16
            )

        n = 2 * TILE + 7
        lengths = [1, 7, 64, 65, 13, 17, 86, 3]
        w = len(lengths)
        q = samples(w, 6, 128) * 1.8
        k, v = samples(n, 128), samples(n, 128)
        tk, tv = samples(w, 86, 128), samples(w, 86, 128)
        reference = []
        for i, end in enumerate(lengths):
            pair = [
                mx.concatenate([a, b[i, :end]], axis=0)[None, None]
                for a, b in ((k, tk), (v, tv))
            ]
            y = mx.fast.scaled_dot_product_attention(
                q[i][None, :, None], *pair, scale=128**-0.5
            )
            reference.append(y[0, :, 0])
        truth = raw(mx.stack(reference))
        lens = mx.array(lengths, mx.int32)
        for ends in ((n,), (8192, n), (64, 128, 16384, n)):
            start, state = 0, None
            for end in ends:
                state = feed(
                    q, k[start:end], v[start:end], tk, tv, lens, state, end == n
                )
                start = end
            np.testing.assert_array_equal(raw(state), truth)
        for width in (1, 7, 8):
            part = (q[:width], tk[:width], tv[:width], lens[:width])
            # The final seven rows are a partial tile. Both odd and even
            # candidate counts must retain their own exact causal path.
            for split in (0, 64, TILE):
                state = None
                if split:
                    state = feed_tiles(
                        part[0], k[:split], v[:split], *part[1:], None, False
                    )
                result = feed_tiles(
                    part[0], k[split:], v[split:], *part[1:], state, True
                )
                np.testing.assert_array_equal(raw(result), truth[:width])
        for bad in (k[:0], k[:-1]):
            with self.assertRaises(ValueError):
                feed_tiles(q, bad, v, tk, tv, lens, None, True)
        with self.assertRaises(ValueError):
            feed(q, k[:65], v[:65], tk, tv, lens, None, False)
        with self.assertRaises(ValueError):
            feed(q, k, v, tk, tv, lens, [q] * 3, True)

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Needs local Qwen")
    def test_rotary_table_exact_and_refuse_poison(self):
        from first_layer import projected

        m = head(DEFAULT_MODEL)
        m.layers = [decoder(DEFAULT_MODEL, 0)]
        n = 65543
        rng = np.random.default_rng(9462)
        token_ids = rng.integers(0, 8000, n, dtype=np.uint32)
        table = FirstLayerTable(m, token_ids)
        self.assertLess(table.nbytes, n * 1024)
        self.assertEqual(len(np.unique(token_ids)), table.distinct)
        chunks = np.pad(token_ids, (0, -n % 512)).reshape(-1, 512)
        rows = [projected(m, row) for row in chunks]
        k, v = [
            mx.concatenate(values, axis=2)[:, :, :n]
            for values in zip(*rows, strict=True)
        ]
        k = m.layers[0].self_attn.rope(k, offset=0)
        q = (
            mx.array(rng.normal(size=(1, 12, 128)).astype(np.float32)).astype(
                mx.bfloat16
            )
            * 4
        )
        tail = (k[:, :, :4], v[:, :, :4])
        with self.assertRaises(ValueError):
            table.attend(q, tail)
        for h in (0, 1):
            table.check(h, (k[0, h], v[0, h]))
        actual = table.attend(q, tail)
        np.testing.assert_array_equal(raw(actual), raw(pair_attention(q, (k, v), tail)))
        with self.assertRaises(ValueError):
            table.check(1, (k[0, 1], -v[0, 1]))
        with self.assertRaises(ValueError):
            table.attend(q, tail)

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Needs local Qwen")
    def test_preserve_short_final_projection_shape(self):
        from first_layer import projected

        m = head(DEFAULT_MODEL)
        m.layers = [decoder(DEFAULT_MODEL, 0)]
        ids = np.random.default_rng(3).integers(0, 151643, 4608)[:4131]
        ids[-4:] = ids[:4]  # Repeated in the short and full projection batches.
        table = FirstLayerTable(m, ids, unpadded=True)
        chunks = [projected(m, ids[t : t + 512]) for t in range(0, len(ids), 512)]
        k, v = (mx.concatenate(z, axis=2) for z in zip(*chunks, strict=True))
        k = m.layers[0].self_attn.rope(k, offset=0)
        for h in range(2):
            table.check(h, (k[0, h], v[0, h]))
        bad = v[0, 1].view(mx.uint16)
        bad[-1, 0] = bad[-1, 0] ^ 1
        with self.assertRaisesRegex(ValueError, "differs"):
            table.check(1, (k[0, 1], bad.view(mx.bfloat16)))
        self.assertEqual(table.checked, {0})

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Needs local Qwen")
    def test_real_streaming_rollback_and_reopen(self):
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(2) as pool:
            s = Session(mode="stock")
            s.ingest_ids(
                encode(
                    s.tok, "After the meeting, add tea to the shopping list. " * 2000
                )[:16501]
            )
            s.save_session(Path(folder) / "data")
            prompt = encode(s.tok, "Then what?")
            ids = s.generate(prompt, 9, False)[0]
            z = s.start(prompt, 9)
            control = [s.forward(z, seq) for seq in (prompt, *([v] for v in ids[:-1]))]
            from dense_reference import fingerprint

            values = [fingerprint(x) for x in control]
            store = s.archive
            reader_ids = s.ids
            reader = SegmentReader(store, pool, reader_ids, 2)
            del z, s, control
            emitted = []
            r = reader.generate(prompt, 9, 6, 2, 0.1, on_tokens=emitted.extend)
            self.assertEqual(ids, emitted)
            self.assertEqual(values, [x["logits_sha256"] for x in r["scores"]])
            self.assertEqual(r["first_layer_words"], 16501 * 512)
            self.assertEqual(r["decoded_bytes"], (len(r["rounds"]) + 1) * 16501 * 28672)
            self.assertEqual(r["kv_bytes_read"], r["decoded_bytes"])
            reader = SegmentReader(store, pool, reader_ids, 2, tiled=True)
            again = reader.generate(prompt, 9, 6, 2, 0.1)
            self.assertEqual(again["scores"], r["scores"])
            self.assertEqual(again["method"], "tiled_tree")
            self.assertEqual(again["tile_rows"], TILE)
            self.assertIsNone(reader.output)
            stopped = reader.generate(prompt, 9, stop_ids={ids[0]})
            self.assertEqual(stopped["scores"], r["scores"][:1])
            self.assertIsNone(reader.output)
            checked = SegmentReader(
                store, pool, reader_ids, 2, tiled=True, table_verify=True
            )
            for width in (6, 1):
                result = checked.generate(prompt, 9, width, 2, 0.1)
                self.assertEqual(result["scores"], r["scores"])
                counts = result["table_verification"]
                rounds = len(result["rounds"])
                self.assertEqual(len(counts["reused_per_round"]), rounds)
                self.assertEqual(sum(counts["reused_per_round"]) > 0, width > 1)
                self.assertEqual(counts["bytes_per_round_saved"], 16501 * 1024)
                self.assertEqual(
                    result["kv_bytes_read"], 16501 * 1024 * (28 + 27 * rounds)
                )
            stopped = checked.generate(prompt, 9, stop_ids={ids[0]})
            self.assertEqual(stopped["scores"], r["scores"][:1])
            self.assertEqual(stopped["table_verification"]["reused_per_round"], [])
            self.assertEqual(stopped["kv_bytes_read"], 16501 * 28672)
