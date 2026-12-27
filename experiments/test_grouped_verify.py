"""Check the rowwise kernels, causal boundaries and adversarial proposals."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from branch_verify import BranchReader
from dense_reference import raw
from grouped_metal import attention_rows, check_backend, project_rows
from grouped_verify import GroupedReader, make_tails, mass_history, paths
from unified_head import UnifiedHead


class TreeLayout(unittest.TestCase):
    def test_private_rows(self):
        nodes = [(-1, [1]), (0, [2]), (0, [3]), (2, [4]), (1, [4])]
        table, lengths = paths(nodes)
        self.assertEqual(lengths, [1, 2, 2, 3, 3])
        x = mx.arange(len(nodes))[:, None, None]
        base = mx.array([[[[-7]]]])
        k, v = make_tails((base, base), (x, x + 10), table)
        self.assertEqual(k[3, 0, :, 0].tolist(), [-7, 0, 2, 3])
        self.assertEqual(v[4, 0, :, 0].tolist(), [-7, 10, 11, 14])
        for invalid in (
            [],
            [(0, [1])],
            nodes + [(1, [4])],
            nodes + [(7, [6])],
            nodes + [(2, [2, 3])],
        ):
            with self.assertRaises(ValueError):
                paths(invalid)

    def test_mass_follows_query(self):
        n = 512
        slab = UnifiedHead(n)
        a = np.zeros((n, 128), dtype=np.float32)
        a[212, 0] = 24
        a[213, 0] = -24
        for buf, data in zip(slab.buffers, (a, a + 3), strict=True):
            buf[:] = memoryview(mx.array(data).astype(mx.bfloat16)).cast("B")
        for sign in (1, -1):
            q = mx.full((1, 6, 1, 128), sign, mx.bfloat16)
            (k, v), idx = mass_history(slab, q, n, 129)
            self.assertEqual(idx[64], 212 if sign == 1 else 213)
            self.assertEqual(k[64, 0].item(), 24 * sign)
            self.assertEqual(v[64, 0].item(), 24 * sign + 3)
        slab.buffers[1][:] = bytes(len(slab.buffers[1]))
        self.assertEqual(v[64, 0].item(), -21)


class MetalOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            check_backend()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_unaligned_suffixes_match_separate_stock_queries(self):
        rng = np.random.default_rng(184)

        def sample(*s):
            return mx.array(rng.standard_normal(s, dtype=np.float32)).astype(
                mx.bfloat16
            )

        lengths = [1, 64, 65, 5, 17, 99, 127]
        w = len(lengths)
        for n in (4096, 8197, 65536):
            q = sample(w, 6, 128) * 1.75
            k, v = sample(n, 128), sample(n, 128)
            tk, tv = sample(w, 128, 128), sample(w, 128, 128)
            result = attention_rows(q, k, v, tk, tv, lengths)
            for i, size in enumerate(lengths):
                joined = [
                    mx.concatenate([a, b[i, :size]], axis=0)[None, None]
                    for a, b in ((k, tk), (v, tv))
                ]
                stock = mx.fast.scaled_dot_product_attention(
                    q[i][None, :, None, :], *joined, scale=128**-0.5
                )
                np.testing.assert_array_equal(raw(result[i]), raw(stock[0, :, 0]))
            # Rows outside each branch can contain arbitrary data.
            poison = mx.arange(128)[None, :, None] >= mx.array(lengths)[:, None, None]
            masked = attention_rows(
                q, k, v, mx.where(poison, 999, tk), mx.where(poison, -999, tv), lengths
            )
            np.testing.assert_array_equal(raw(masked), raw(result))
            with self.assertRaises(ValueError):
                attention_rows(q, k, v, tk, tv, [129] * w)

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires Qwen")
    def test_projection_tiles_and_widths(self):
        from native import DEFAULT_MODEL
        from staged_dense import decoder

        block = decoder(DEFAULT_MODEL, 3)
        rng = np.random.default_rng(21)
        for module in (
            block.self_attn.k_proj,
            block.self_attn.o_proj,
            block.mlp.up_proj,
            block.mlp.down_proj,
        ):
            values = mx.array(
                rng.standard_normal((16, module.weight.shape[1]), dtype=np.float32)
            ).astype(mx.bfloat16)
            stock = mx.concatenate([module(values[i : i + 1]) for i in range(16)])
            for width in (1, 2, 5, 6, 8, 9, 10, 16):
                np.testing.assert_array_equal(
                    raw(project_rows(values[:width], module)), raw(stock[:width])
                )

    @unittest.skipUnless(os.getenv("CHECK_MODEL") == "1", "Requires Qwen")
    def test_reject_then_correct_keeps_all_scores(self):
        from experiment import encode
        from kv_rebuild import Session

        with tempfile.TemporaryDirectory() as tmp:
            s = Session(mode="stock")
            s.ingest_ids(encode(s.tok, "Memory for a meeting. " * 1200)[:4096])
            root = Path(tmp) / "session"
            s.save_session(root)
            prompt = encode(s.tok, "What happened next?")
            stock = s.generate(prompt, 10, False)[0]
            del s
            s = Session(mode="exact").open(root)
            target = BranchReader(s.archive, s.net, layers=s.net.layers)
            baseline = target.generate(prompt, 10, depth=0)
            self.assertEqual(stock, [row["token"] for row in baseline["scores"]])
            verifier = GroupedReader(s.archive, s.net, layers=s.net.layers)
            emitted = []

            def poison(cache, sparse, token, depth, breadth):
                i = len(emitted)
                wrong = (stock[i] + 1) % 151936
                nodes = [(0, [wrong]), (0, [stock[i]])]
                if depth >= 2:
                    nodes.extend([(1, [0]), (2, [stock[i + 1]])])
                return nodes

            with patch.object(verifier, "draft_nodes", side_effect=poison):
                actual = verifier.generate(
                    prompt, 10, 2, 2, 256, on_tokens=emitted.extend
                )
            self.assertEqual(stock, emitted)
            self.assertEqual(actual["rounds"][1]["selected"], 4)
            self.assertEqual(actual["scores"], baseline["scores"])
            self.assertLess(actual["kv_bytes_read"], baseline["kv_bytes_read"])
            replay = verifier.generate(prompt, 10, 3, 3, 256)
            self.assertEqual(replay["scores"], baseline["scores"])
