"""Relations between conventional MLX-LM cache updates and bounded disk reads."""

import fcntl
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from native import DEFAULT_MODEL
from query_boundary import FirstLayerFiles, read_queries, reference, verify
from staged_dense import decoder, head


class QueryBoundaryTests(unittest.TestCase):
    def test_mismatch_fails(self):
        a = {"hidden": "same", "elements": 5, "seconds": 1}
        verify([[a]], [[{**a, "seconds": 2}]])
        for wrong in (
            [[{**a, "hidden": "other"}]],
            [[{**a, "elements": 4}]],
            [[a, a]],
            [],
        ):
            with self.assertRaises(ValueError):
                verify([[a]], wrong)

    @unittest.skipUnless(
        os.getenv("CHECK_MODEL") == "1" and hasattr(fcntl, "F_NOCACHE"),
        "Needs Qwen and macOS",
    )
    def test_two_reader_modes_after_last_input(self):
        mx.set_cache_limit(8 << 20)
        rng = np.random.default_rng(724)
        ids = rng.integers(0, 140000, 2048, dtype="<u4")
        prompts = [[[7, 21, 999], [198]], [[70, 21, 995, 43], [198]]]
        model = SimpleNamespace(
            embed_tokens=head(DEFAULT_MODEL).embed_tokens,
            layers=[decoder(DEFAULT_MODEL, 0)],
        )
        hashes, expected, _ = reference(model, ids, prompts)
        for ahead in (True, False):
            with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
                store = FirstLayerFiles(Path(tmp), pool, model, ids)
                self.assertEqual(hashes, store.hashes)
                actual = read_queries(model, store, prompts, ahead)
                verify(actual, expected)
                self.assertEqual(store.packed_read, 4 * store.packed_bytes)
