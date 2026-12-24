"""Negative controls for reference inputs, cache contents and greedy verification."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
from mlx_lm.models.cache import KVCache

import full_reference as audit
from dense_reference import BLOCK, CONTEXT, QUESTIONS, fingerprint
from reference_checkpoint import Journal


class Fixture:
    def __init__(self, keys, values):
        self.data = {"k": keys, "v": values}

    def read_head_into(self, layer, head, key, buf):
        self.layer = layer
        raw = memoryview(self.data[key].view(mx.uint16)).cast("B")
        size = len(buf)
        buf[:] = raw[head * size : (head + 1) * size]


def guesses():
    return [
        {
            "prefix": CONTEXT,
            "question": i,
            "input_tokens": 3,
            "scores": [
                {"token": j + 1, "hidden_sha256": "abc", "logits_sha256": "def"}
                for j in range(4)
            ],
        }
        for i in range(len(QUESTIONS))
    ]


class VerificationTests(unittest.TestCase):
    def test_restart_and_changed_inputs(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "reference"
            state = Journal(path, {"source": "one"})
            self.assertFalse(state.ready())
            # Interrupted scratch file before the first committed depth.
            (path / "pending.bf16").write_bytes(b"partial")
            state = Journal(path, {"source": "one"})
            self.assertFalse(state.ready())
            chunks = [mx.random.normal((1, 512, 1536)).astype(mx.bfloat16)]
            branches = [
                [
                    mx.random.normal((1, n, 1536)).astype(mx.bfloat16)
                    for n in (5, 1, 1, 1)
                ]
            ]
            sig = [["a", "b"], ["c", "d"]]
            state.commit(chunks, branches, sig[:1], [0.1])
            with self.assertRaisesRegex(ValueError, "Different audit"):
                Journal(path, {"source": "two"}).ready()
            restored = Journal(path, {"source": "one"})
            self.assertTrue(restored.ready())
            widths = [[512], [5, 1, 1, 1]]
            with self.assertRaisesRegex(ValueError, "fingerprints"):
                restored.restore(widths, sig[::-1])
            h, q, checks, times = restored.restore(widths, sig)
            for x, y in zip(chunks + branches[0], h + q[0], strict=True):
                self.assertEqual(fingerprint(x), fingerprint(y))
            self.assertEqual((checks, times), (sig[:1], [0.1]))
            restored.commit(h, q, sig, [0.1, 0.2])
            self.assertFalse(restored.data(1).exists())
            restored.data(2).write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                restored.restore(widths, sig)

    def test_anchor_padding_and_mutation(self):
        shape = (1, 2, BLOCK, 128)
        keys, values = [mx.random.normal(shape).astype(mx.bfloat16) for _ in range(2)]
        mx.eval(keys, values)
        data = Fixture(keys, values)
        signatures = [[fingerprint(t) for t in (keys, values)]]
        cache = audit.init_cache(0, 2 * BLOCK, BLOCK, data, signatures)
        self.assertIsInstance(cache, KVCache)
        self.assertEqual(cache.offset, BLOCK)
        self.assertEqual(
            [fingerprint(t) for t in cache.keys_and_values()], signatures[0]
        )
        bad = Fixture(values, keys)
        with self.assertRaisesRegex(ValueError, "Bad anchor"):
            audit.init_cache(0, 2 * BLOCK, BLOCK, bad, signatures)

    def test_past_context_requires_opt_in(self):
        rows = guesses()
        with patch.object(audit, "encode", return_value=[4, 6, 7]):
            with self.assertRaisesRegex(ValueError, "context"):
                audit.branch_inputs(None, rows, CONTEXT, False)
            inputs = audit.branch_inputs(None, rows, CONTEXT, True)
            self.assertEqual(inputs[0], [[4, 6, 7], [1], [2], [3]])
            rows[0]["prefix"] -= BLOCK
            with self.assertRaisesRegex(ValueError, "complete input"):
                audit.branch_inputs(None, rows, CONTEXT, True)

    def test_any_earlier_mismatch_invalidates_continuation(self):
        ref = guesses()
        self.assertEqual(audit.verify_choices(ref, ref), 12)
        for key in ("token", "hidden_sha256", "logits_sha256"):
            proposed = deepcopy(ref)
            proposed[1]["scores"][0][key] = 0
            with self.assertRaisesRegex(ValueError, "branch 1 at step 0"):
                audit.verify_choices(ref, proposed)
        with self.assertRaises(ValueError):
            audit.verify_choices(ref, ref[:-1])
