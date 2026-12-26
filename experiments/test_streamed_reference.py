"""Controls for the allocation-bounded full-width verifier and split reader."""

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
from tokenizers import Tokenizer

import dense_heads
from dense_reference import BLOCK, QUESTIONS, digest, fingerprint, raw
from experiment import encode
from full_reference import init_cache, tensor_signature
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS
from packed_archive import UncachedArchive, segment_path
from packed_probe import predict
from reference_checkpoint import Journal
from staged_dense import HIDDEN
from streamed_reference import FullWidthBuffer, forward, read_rows


def pair(n):
    shape = (1, 2, n, 128)
    return tuple(mx.random.normal(shape).astype(mx.bfloat16) for _ in range(2))


REPORTS = Path(__file__).resolve().parents[1] / "runs/research"


def query_manifest(source, build):
    """Recreate a checked prefix from immutable segments, even after an append."""
    raw = (source / "packed.json").read_bytes()
    meta = json.loads(raw)
    info = build["identity"]
    if meta["identity"]["tokens"] > info["tokens"]:
        meta["segments"] = meta["segments"][: len(build["segments"])]
        meta["identity"] = info
        raw = json.dumps(meta, indent=2).encode()
    if meta["identity"] != info or sha256(raw).hexdigest() != build["manifest_sha256"]:
        raise ValueError("Different prefix manifest")
    return raw, meta["segments"]


class DirectTests(unittest.TestCase):
    def test_older_manifest(self):
        """A later segment is irrelevant. A changed earlier file is not."""
        earlier = {"identity": {"tokens": 1024}, "segments": [{"file": "first"}]}
        expected = json.dumps(earlier, indent=2).encode()
        build = dict(earlier, manifest_sha256=sha256(expected).hexdigest())
        later = {"identity": {"tokens": 2048}, "segments": [*earlier["segments"], {}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "packed.json"
            path.write_text(json.dumps(later))
            self.assertEqual(
                query_manifest(root, build), (expected, earlier["segments"])
            )
            self.assertEqual(json.loads(path.read_bytes()), later)
            later["segments"][0] = {"file": "other"}
            path.write_text(json.dumps(later))
            with self.assertRaisesRegex(ValueError, "prefix manifest"):
                query_manifest(root, build)

    @contextmanager
    def query_files(self, source, build):
        raw, parts = query_manifest(source, build)
        info = build["identity"]
        self.assertEqual(
            digest(DEFAULT_MODEL / "model.safetensors"), info["weights_sha256"]
        )
        self.assertEqual(digest(DEFAULT_MODEL / "config.json"), info["config_sha256"])
        proof = json.loads((REPORTS / "inputs-4194304.json").read_bytes())
        self.assertEqual(
            digest(DEFAULT_MODEL / "tokenizer.json"), proof["tokenizer_sha256"]
        )
        self.addCleanup(mx.set_cache_limit, mx.set_cache_limit(8 << 20))
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
            root = Path(tmp)
            (root / "packed.json").write_bytes(raw)
            for part in parts:
                for layer, files in enumerate(part["layers"]):
                    for h, key in files:
                        path = segment_path(source, part["start"], layer, int(h), key)
                        (root / path.name).symlink_to(path)
            self.assertFalse((root / "history.qbc").exists())
            archive = UncachedArchive(root, info, pool)
            self.assertEqual(archive.packed_bytes, build["packed_bytes"])
            yield archive
            self.assertFalse((root / "history.qbc").exists())

    def traced(self, archive, prompt, steps):
        project, read_pair = dense_heads.project, archive.read_pair
        projections, heads = [], []

        def trace(block, rows, cache):
            projections.append((cache.layer, cache.offset, rows.shape[1]))
            return project(block, rows, cache)

        def load(layer, head, keys, values):
            heads.append((layer, head))
            return read_pair(layer, head, keys, values)

        n = archive.size
        with (
            patch.object(dense_heads, "project", trace),
            patch.object(archive, "read_pair", load),
        ):
            row = predict(DEFAULT_MODEL, archive, n, prompt, steps, False)
        expected = []
        offset = n
        for width in [len(prompt)] + [1] * (steps - 1):
            expected.extend((layer, offset, width) for layer in range(LAYERS))
            offset += width
        self.assertEqual(projections, expected)
        self.assertEqual(heads, [divmod(i, 2) for i in range(2 * LAYERS)] * steps)
        self.assertEqual(row["read_bytes"], steps * n * BYTES_PER_POSITION)
        self.assertEqual(row["packed_bytes_read"], steps * archive.packed_bytes)
        row["positions"] = [
            [offset, width] for _, offset, width in projections[::LAYERS]
        ]
        row["projections"] = len(projections)
        row["head_reads"] = len(heads)
        return row

    @unittest.skipUnless(os.getenv("CHECK_TRACE_CACHE"), "Requires packed K/V")
    def test_all_prompts_without_input(self):
        """Trace all three independent greedy continuations with no token tape."""
        source = Path(os.environ["CHECK_TRACE_CACHE"]).resolve()
        latest = json.loads((source / "packed.json").read_bytes())["identity"]["tokens"]
        n = int(os.environ.get("CHECK_TRACE_PREFIX", latest))
        if n == 3072:
            build_path = source.parent / "build-3072.json"
            reference = source.parent / "stock-3072.json"
        else:
            build_path = REPORTS / f"seg-{n}.json"
            reference = REPORTS / f"audit-{n}.json"
        build = json.loads(build_path.read_bytes())
        audit = json.loads(reference.read_bytes())
        self.assertEqual(build["identity"]["tokens"], n)
        self.assertEqual(audit["identity"], build["identity"])
        self.assertEqual(audit["build_sha256"], digest(build_path))
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["method"], "stock_layer_audit")
        self.assertEqual(len(audit["branches"]), len(QUESTIONS))
        self.assertEqual(audit["predictions"], 12)
        tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
        rows = []
        with self.query_files(source, build) as archive:
            for j, question in enumerate(QUESTIONS):
                prompt = encode(tok, question)
                result = self.traced(archive, prompt, 4)
                # Retain the measured geometry and digests, excluding variable times.
                rows.append(
                    {k: v for k, v in result.items() if k not in ("first_s", "seconds")}
                )
                expected = audit["branches"][j]
                self.assertEqual(
                    (
                        expected["question"],
                        expected["prefix"],
                        expected["input_tokens"],
                    ),
                    (j, n, len(prompt)),
                )
                self.assertEqual(result["scores"], expected["scores"])
        proof = {
            "prefix": n,
            "manifest_sha256": build["manifest_sha256"],
            "reference_sha256": digest(reference),
            "branches": rows,
        }
        saved = REPORTS / f"trace-{n}.json"
        if n != 3072 and saved.exists():
            self.assertEqual(proof, json.loads(saved.read_bytes()))
        print(json.dumps(proof, indent=2))

    def test_trim_and_overwrite_both_heads(self):
        cache = FullWidthBuffer(init_cache(0, BLOCK, 0, None, None))
        self.assertFalse(hasattr(cache, "bits"))
        prefix = pair(BLOCK)
        cache.update_and_fetch(*prefix)
        cache.update_and_fetch(*pair(11))
        self.assertEqual(cache.trim(11), 11)
        replacement = pair(6)
        observed = cache.update_and_fetch(*replacement)
        for p, r, t in zip(prefix, replacement, observed, strict=True):
            self.assertEqual(
                fingerprint(mx.concatenate([p, r], axis=2)), fingerprint(t)
            )
        self.assertEqual(cache.offset, BLOCK + 6)
        with self.assertRaisesRegex(ValueError, "append"):
            cache.update_and_fetch(*pair(BLOCK))
        self.assertEqual(cache.offset, BLOCK + 6)
        self.assertEqual(
            [tensor_signature(x, BLOCK) for x in (cache.keys, cache.values)],
            [fingerprint(x) for x in prefix],
        )

    def test_unpublished_layer_does_not_replace_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            first = Journal(path, {"input": 1})
            row = mx.zeros((1, 2, HIDDEN), dtype=mx.bfloat16)
            first.commit([row], [], [["a", "b"]], [1.1])
            with (
                self.assertRaises(InterruptedError),
                first.writing([["a", "b"], ["c", "d"]], [1.1, 2]) as append,
            ):
                append(row)
                raise InterruptedError
            restarted = Journal(path, {"input": 1})
            source, hashes, _ = restarted.validated([["a", "b"], ["c", "d"]])
            self.assertEqual(hashes, [["a", "b"]])
            with source.open("rb") as stream:
                self.assertEqual(fingerprint(read_rows(stream, 2)), fingerprint(row))
                with self.assertRaisesRegex(ValueError, "Truncated"):
                    read_rows(stream, 1)

    def test_incomplete_and_contaminated_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "in"
            f.write_bytes(
                raw(mx.zeros((1, BLOCK + 4, HIDDEN), dtype=mx.bfloat16)).tobytes()
            )
            kv = pair(BLOCK)
            expected = [fingerprint(x) for x in kv]
            starts = []

            def step(layer, cache, rows):
                starts.append(cache.offset)
                w = rows[0].shape[1]
                cache.update_and_fetch(*(kv if w == BLOCK else pair(w)))

            def check(widths, target):
                starts.clear()
                cache = FullWidthBuffer(init_cache(0, BLOCK, 0, None, None))
                with patch("streamed_reference.pass_rows", step):
                    return forward(
                        None, cache, f, lambda x: None, widths, BLOCK, target
                    )

            widths = [[BLOCK], [1, 1], [2]]
            self.assertEqual(check(widths, expected), expected)
            self.assertEqual(starts, [0, BLOCK, BLOCK + 1, BLOCK])
            with self.assertRaisesRegex(ValueError, "Different full-width"):
                check(widths, ["bad", "value"])
            self.assertEqual(starts, [0])
            with self.assertRaisesRegex(ValueError, "Unexpected reference"):
                check([[BLOCK], [3]], expected)
            with self.assertRaisesRegex(ValueError, "Truncated"):
                check([[BLOCK], [5]], expected)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                check([[BLOCK - 1], [5]], expected)
