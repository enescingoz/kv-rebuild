"""Test score alignment, checkpoint integrity and isolation of the extra branch rows."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx

from reference_quality import (
    BIN,
    BLOCK,
    CONTEXT,
    HIDDEN,
    LAYERS,
    checked_source,
    digest,
    restore,
    save,
    score_tile,
    settings,
)


class QualityTests(unittest.TestCase):
    def test_labels_include_cross_block_target_except_at_end(self):
        with mx.stream(mx.cpu):
            logits = mx.array([[2.0, 0.0], [1.0, 3.0], [4.0, 2.0]])
            for labels in ([0, 0], [0, 0, 0]):
                hits, losses = score_tile(logits, labels)
                self.assertEqual(hits.tolist(), [True, False, True][: len(labels)])
                for hit, loss in zip(hits, losses, strict=True):
                    self.assertAlmostEqual(
                        float(loss),
                        math.log1p(math.exp(-2)) + (0 if hit else 2),
                        places=5,
                    )
            for scores, labels in [
                (logits, [1]),
                (logits, []),
                (logits, [1] * 4),
                (logits[None], [1]),
            ]:
                with self.assertRaises(ValueError):
                    score_tile(scores, labels)

    def test_refuse_changed_or_damaged_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            info = {"identity": {"tokens": 2 * CONTEXT}, "key": "one"}
            rows = [{"offset": i} for i in range(0, BIN, BLOCK)]
            checks = [{"end": r["offset"] + BLOCK} for r in rows]
            self.assertEqual(restore(path, info), ([], [], 0.0))
            save(path, info, rows, checks, 3.5)
            self.assertEqual(restore(path, info), (rows, checks, 3.5))
            with self.assertRaises(ValueError):
                restore(path, {**info, "key": "two"})
            path.write_text(path.read_text().replace("3.5", "4.5"))
            with self.assertRaises(ValueError):
                restore(path, info)
            for scores, markers in [
                (rows[:-1], checks),
                (rows, checks[:-1]),
                (list(reversed(rows)), checks),
            ]:
                save(path, info, scores, markers, 0.0)
                with self.assertRaises(ValueError):
                    restore(path, info)

    def test_require_from_zero_reference_with_exact_file_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(
                json.dumps(
                    {
                        "max_position_embeddings": CONTEXT,
                        "rope_theta": 1000000,
                        "rope_scaling": None,
                        "use_sliding_window": False,
                    }
                )
            )
            args = SimpleNamespace(checkpoint=root, model=root)
            info = {"tokens": BLOCK}
            native = {"blocks": [{}] * (CONTEXT // BLOCK)}
            layers = [["k", "v"]] * LAYERS
            branch = {"input_tokens": 3, "scores": [{}] * 4}
            control = {
                "method": "stock_layer_audit",
                "passed": True,
                "anchor_tokens": 0,
                "anchor_sha256": None,
                "independently_computed_rows": BLOCK,
                "identity": info,
                "context": settings(root),
                "build_sha256": "build",
                "probe_sha256": "probe",
                "layer_sha256": layers,
                "branches": [branch],
            }
            source = root / f"hidden-{LAYERS}.bf16"
            source.write_bytes(bytes(2 * HIDDEN * (BLOCK + 6)))
            checksum = digest(source)
            meta = {
                "inputs": {
                    "identity": info,
                    "implementation": digest(
                        Path(__file__).resolve().parents[1] / "full_reference.py"
                    ),
                    "anchor": None,
                    "build": "build",
                    "probe": "probe",
                },
                "hashes": layers,
                "sha256": checksum,
            }
            (root / "audit.json").write_text(json.dumps(meta))
            self.assertEqual(
                checked_source(args, info, control, native), (source, checksum)
            )
            for override in (
                {"anchor_tokens": 1},
                {"passed": False},
                {"branches": []},
                {"probe_sha256": "wrong"},
            ):
                with self.assertRaises(ValueError):
                    checked_source(args, info, {**control, **override}, native)
            with source.open("r+b") as f:
                f.write(b"X")
            with self.assertRaises(ValueError):
                checked_source(args, info, control, native)
