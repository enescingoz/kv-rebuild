"""Causal isolation and fallback checks for a shared prompt and candidate scan."""

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

import proposal_bank
from dense_reference import fingerprint, raw
from experiment import encode
from joint_prompt import JointReader, pilot_ids, prompt_paths
from kv_rebuild import Session
from prefetch_head import PrefetchHead


class Paths(unittest.TestCase):
    def test_pilot_uses_only_actual_history_in_original_order(self):
        with self.assertRaises(ValueError):
            pilot_ids(range(23), True)
        for n in (24, 4131, 65536, 130560, 2097152):
            ids = range(39, 39 + n)
            sampled = pilot_ids(ids, True)
            self.assertEqual(sampled, [39 + i * (n - 1) // 23 for i in range(24)])
            self.assertEqual(pilot_ids(ids, False), list(ids[-24:]))

    def test_separate_first_tokens_and_descendants(self):
        prompt = (-1, [1, 2, 3])
        nodes = [prompt, (0, [4]), (0, [5]), (2, [4]), (1, [6]), (3, [7])]
        self.assertEqual(
            prompt_paths(nodes, set()), [[0], [1], [1, 2], [0, 3], [1, 2, 4]]
        )
        self.assertEqual(prompt_paths([prompt], set()), [])
        for bad in (
            [],
            [(0, [7])],
            [(-1, [])],
            [prompt, (1, [8])],
            [prompt, (0, [5, 6])],
            [prompt, (0, [6]), (0, [6])],
            [prompt, (0, [9])],
            [prompt, *[(i, [5]) for i in range(33)]],
        ):
            with self.assertRaises(ValueError):
                prompt_paths(bad, {9})


class ProposalFile(unittest.TestCase):
    def test_private_contents_checked_and_existing_file_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            bank = [None]
            base = {}
            n = 5
            expected = sha256()
            for l in range(1, 28):
                k = mx.full((1, 2, n, 128), l, mx.bfloat16)
                bank.append((k, -k, mx.zeros((1, 2, n), mx.float32)))
                for h in range(2):
                    pos = np.arange(n, dtype="<i4")
                    base[l, h] = (pos, np.zeros(n, dtype=np.float32))
                    expected.update(pos.tobytes())
            path = Path(temp) / "private.safetensors"
            key = {"format": "test", "manifest": "abc"}
            checksum = proposal_bank.save(path, key, bank, base)
            self.assertFalse(path.stat().st_mode & 0o077)
            with self.assertRaises(FileExistsError):
                proposal_bank.save(path, key, bank, base)
            with self.assertRaisesRegex(ValueError, "archive"):
                proposal_bank.load(path, dict(key, manifest="different"), n, 32768)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                proposal_bank.load(path, key, n + 1, 32768)
            loaded, positions, sample, verified = proposal_bank.load(
                path, key, n, 32768
            )
            self.assertEqual((verified, sample), (checksum, expected.hexdigest()))
            for l in range(1, 28):
                for a, b in zip(loaded[l], bank[l], strict=True):
                    self.assertTrue(mx.array_equal(a, b).item())
                for h in range(2):
                    np.testing.assert_array_equal(positions[l, h][0], base[l, h][0])
            data, meta = mx.load(path, return_metadata=True)
            data["k1"] = data["k1"] + 1
            bad = path.with_name("changed.safetensors")
            mx.save_safetensors(bad, data, meta)
            with self.assertRaisesRegex(ValueError, "contents"):
                proposal_bank.load(bad, key, n, 32768)
            data["p1"] = mx.zeros((2, n), mx.int32)
            duplicate = path.with_name("duplicate.safetensors")
            mx.save_safetensors(duplicate, data, meta)
            with self.assertRaisesRegex(ValueError, "ordered"):
                proposal_bank.load(duplicate, key, n, 32768)


class OverlappedPrompt(unittest.TestCase):
    def test_private_suffixes_and_buffer_rotation(self):
        # Don't force a result until both buffers have been reused repeatedly.
        n = 4096
        rng = np.random.default_rng(3319)

        def data(*shape):
            return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(
                mx.bfloat16
            )

        chunks = [raw(data(n, 128)).tobytes() for _ in range(12)]

        class Archive:
            size = n

            @staticmethod
            def read_head_into(layer, head, key, target):
                target[:] = chunks[4 * layer + 2 * head + int(key == "v")]

        queries = [
            (data(1, 6, w, 128), (data(1, 2, w, 128), data(1, 2, w, 128)))
            for w in (1, 6, 9, 17)
        ]

        def run(keys_only, overlap):
            out = []
            store = Archive()
            with PrefetchHead(
                n + 17, layers=3, keys_only=keys_only, overlap=overlap
            ) as stream:
                for layer in range(3):
                    for h in range(2):
                        stream.load(store, layer, h, n)
                        for q, tail in queries:
                            out.append(stream.attend(q, 128**-0.5, n, tail))
            self.assertIsNone(stream.reading)
            return [fingerprint(y) for y in out]

        expected = run(False, False)
        self.assertEqual(len(set(expected)), 24)
        for keys in (True, False):
            self.assertEqual(run(keys, True), expected)

    def test_reject_malformed_and_growing_suffixes(self):
        class Archive:
            size = 4096

            def read_pair(self, layer, head, k, v):
                k[:] = bytes(len(k))
                v[:] = bytes(len(v))

        archive = Archive()
        q = mx.ones((1, 6, 1, 128), mx.bfloat16)
        k = mx.ones((1, 2, 1, 128), mx.bfloat16)
        with PrefetchHead(4097, layers=1, overlap=True) as stream:
            stream.load(archive, 0, 0, 4096)
            for pair in (
                (k,),
                (k[0], k),
                (k, k.astype(mx.float32)),
                (k, k[:, :1]),
                (mx.tile(k, (1, 1, 2, 1)),) * 2,
            ):
                with self.assertRaises(ValueError):
                    stream.attend(q, 128**-0.5, 4096, pair)
            stream.attend(q, 128**-0.5, 4095, (k, k))
            with self.assertRaises(ValueError):
                stream.attend(q, 128**-0.5, 4096, (k, k))
            stream.load(archive, 0, 1, 4096)

    def test_abort_waits_for_pending_read(self):
        class Archive:
            size = 4096

            def read_pair(self, layer, head, k, v):
                k[:] = bytes(len(k))
                v[:] = bytes(len(v))

        q = mx.ones((1, 6, 1, 128), mx.bfloat16)
        k = mx.zeros((1, 2, 1, 128), mx.bfloat16)
        with (
            self.assertRaisesRegex(RuntimeError, "cancelled"),
            PrefetchHead(4097, layers=1, overlap=True) as stream,
        ):
            stream.load(Archive(), 0, 0, 4096)
            y = stream.attend(q, 128**-0.5, 4096, (k, k))
            raise RuntimeError("cancelled")
        self.assertIsNone(stream.reading)
        self.assertFalse(stream.active)
        self.assertEqual(mx.max(mx.abs(y)).item(), 0)


@unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Needs local Qwen")
class VerifyJoint(unittest.TestCase):
    def test_saved_sample_never_bypasses_archive_checks(self):
        with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(2) as pool:
            store = Session(mode="stock")
            store.ingest_ids(
                encode(store.tok, "Window seats face the lake. " * 1024)[:4131]
            )
            store.save_session(Path(temp) / "kv")
            path = Path(temp) / "draft.safetensors"

            def open_reader(*, spread=False):
                return JointReader(
                    store.archive,
                    pool,
                    store.ids,
                    rank_rows=32768,
                    overlap=True,
                    pilot_file=path,
                    spread=spread,
                )

            a = open_reader()
            self.assertEqual(a.pilot["bank_mode"], "write")
            prompt = encode(store.tok, "Which seats face the lake?")
            ref = a.generate(prompt, 5, 4, 2, 0.1)
            b = open_reader()
            self.assertEqual(b.pilot["bank_mode"], "read")
            self.assertEqual(b.pilot["kv_bytes_read"], 0)
            self.assertEqual(b.table.checked, set())
            events = []
            with patch.object(
                store.archive,
                "finish_prompt",
                side_effect=lambda: events.append("checked"),
                create=True,
            ):
                result = b.generate(
                    prompt, 5, 4, 2, 0.1, on_tokens=lambda _: events.append("emit")
                )
            self.assertEqual(events[:2], ["checked", "emit"])
            self.assertEqual(events.count("checked"), 1)
            self.assertEqual(b.table.checked, {0, 1})
            self.assertEqual(b.signature, a.signature)
            for key in ("scores", "kv_bytes_read", "decoded_bytes", "refresh"):
                self.assertEqual(result[key], ref[key])
            self.assertEqual(
                b.generate([42], 1)["scores"], a.generate([42], 1)["scores"]
            )
            with self.assertRaisesRegex(ValueError, "pilot configuration"):
                open_reader(spread=True)
            saved = path
            path = Path(temp) / "spread.safetensors"
            spread = open_reader(spread=True)
            self.assertEqual(spread.pilot["queries_per_head"], 24)
            self.assertNotEqual(spread.pilot["prompt_sha256"], a.pilot["prompt_sha256"])
            fresh = spread.generate(prompt, 5, 4, 2, 0.1)
            self.assertEqual(fresh["scores"], ref["scores"])
            reopened = open_reader(spread=True)
            self.assertEqual(reopened.pilot["bank_mode"], "read")
            self.assertEqual(
                reopened.generate(prompt, 5, 4, 2, 0.1)["scores"], ref["scores"]
            )
            with self.assertRaisesRegex(ValueError, "pilot configuration"):
                open_reader()
            path = saved
            broken = open_reader()
            emitted = []
            with (
                patch.object(
                    store.archive,
                    "finish_prompt",
                    side_effect=ValueError("damaged archive"),
                    create=True,
                ),
                self.assertRaisesRegex(ValueError, "damaged archive"),
            ):
                broken.generate(prompt, 1, on_tokens=emitted.extend)
            with self.assertRaisesRegex(RuntimeError, "Reopen"):
                broken.generate(prompt, 1, on_tokens=emitted.extend)
            self.assertFalse(emitted)

    def test_wrong_first_guess_true_sibling_and_partial_fallback(self):
        with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(2) as pool:
            store = Session(mode="stock")
            store.ingest_ids(
                encode(store.tok, "The train leaves from platform seven. " * 900)[:4131]
            )
            store.save_session(Path(temp) / "kv")
            prompt = encode(
                store.tok,
                "Which platform is the train leaving from? The train leaves from",
            )
            cache = store.start(prompt, 7)
            expected = []
            hashes = []
            for _ in range(7):
                logits = store.forward(cache, prompt if not expected else expected[-1:])
                expected.append(mx.argmax(logits).item())
                hashes.append(fingerprint(logits))
            engine = JointReader(store.archive, pool, store.ids, rank_rows=32768)
            self.assertEqual(engine.pilot["kv_bytes_read"], len(store.ids) * 28672)
            other = next(i for i in range(12) if i not in expected)
            # This fixture deliberately places the correct path on a sibling
            # after a false subtree, then checks the verifier's own correction.
            nodes = [
                (-1, prompt),
                (0, [other]),
                (1, [expected[1]]),
                (0, [expected[0]]),
                (3, [expected[1]]),
                (4, [other]),
            ]
            batches = []
            with patch("joint_prompt.proposals", return_value=nodes):
                case = engine.generate(prompt, 7, 5, 2, 0.1, on_tokens=batches.append)
            self.assertEqual(case["initial"]["chosen"], 4)
            self.assertEqual(case["initial"]["released"], 3)
            self.assertEqual(batches[0], tuple(expected[:3]))
            self.assertEqual([t for batch in batches for t in batch], expected)
            self.assertEqual([r["logits_sha256"] for r in case["scores"]], hashes)
            self.assertAlmostEqual(
                case["decode_tps"], 4 / (case["total_s"] - case["first_s"])
            )
            self.assertEqual(
                case["kv_bytes_read"],
                len(store.ids) * (28 + 27 * len(case["rounds"])) * 1024,
            )
            with patch("joint_prompt.proposals", return_value=nodes[:3]):
                case = engine.generate(prompt, 7, width=5)
            self.assertEqual(case["initial"]["chosen"], 0)
            self.assertEqual(case["initial"]["released"], 1)
            self.assertEqual([r["logits_sha256"] for r in case["scores"]], hashes)

            def reject(_):
                with self.assertRaises(RuntimeError):
                    engine.generate(prompt, 1)
                raise ValueError("caller cancelled")

            with self.assertRaisesRegex(ValueError, "caller cancelled"):
                engine.generate(prompt, 1, on_tokens=reject)
            single = engine.generate(prompt, 1)
            self.assertEqual(single["scores"][0]["logits_sha256"], hashes[0])
            self.assertEqual(single["rounds"], [])
            self.assertIsNone(single["decode_tps"])
            whole = engine.generate(prompt, 7, width=8, stop_ids={expected[0]})
            self.assertEqual(whole["scores"], single["scores"])
            self.assertEqual(whole["rounds"], [])
            # Same true suffix and sibling path with the prompt on another
            # Metal queue. Compare the actual full-precision fingerprints.
            concurrent = JointReader(
                store.archive, pool, store.ids, rank_rows=32768, overlap=True
            )
            with patch("joint_prompt.proposals", return_value=nodes):
                parallel = concurrent.generate(prompt, 7, 5, 2, 0.1)
            self.assertEqual([r["logits_sha256"] for r in parallel["scores"]], hashes)
            self.assertEqual(parallel["initial"]["chosen"], 4)
            self.assertEqual(parallel["joint_dispatch"], "overlap")
