"""Pin real cross-build fingerprints and reject incomplete or damaged inputs."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from history_readback import read_part
from packed_archive import FORMAT, segment_path
from sealed_readback import CONTEXT, CONTROLS, LAYERS, digest, sealed

RUNS = CONTROLS.parent / "research"


class SealedChecks(unittest.TestCase):
    def setUp(self):
        self.part = {
            "start": 0,
            "rows": CONTEXT,
            "layers": [dict.fromkeys(("0k", "0v", "1k", "1v")) for _ in range(LAYERS)],
        }
        self.entry = {"end": CONTEXT, "layers": [{} for _ in range(LAYERS)]}
        self.state = {
            "identity": {"tokens": 2 * CONTEXT},
            "format": FORMAT,
            "segment": CONTEXT,
            "reports": [self.entry],
            "segments": [self.part],
            "current": {"start": CONTEXT, "rows": CONTEXT, "layers": [{}] * LAYERS},
        }

    def test_never_include_an_unsealed_segment(self):
        self.assertEqual(sealed(self.state, CONTEXT), ([self.part], [self.entry]))
        for n in (0, -CONTEXT, CONTEXT + 512, 2 * CONTEXT):
            with self.subTest(n=n), self.assertRaises(ValueError):
                sealed(self.state, n)

    def test_gap_or_missing_head(self):
        self.part["start"] = 512
        with self.assertRaises(ValueError):
            sealed(self.state, CONTEXT)
        self.part["start"] = 0
        del self.part["layers"][27]["1v"]
        with self.assertRaises(ValueError):
            sealed(self.state, CONTEXT)

    def test_reject_same_length_corruption(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            segment_path(root, 0, 0, 0, "k").write_bytes(b"other")
            self.part["layers"][0]["0k"] = {
                "bytes": 5,
                "sha256": sha256(b"known").hexdigest(),
            }
            with self.assertRaisesRegex(ValueError, "manifest"):
                read_part(root, self.part, 0, 0, "k")

    def test_recorded_comparison(self):
        result = json.loads((RUNS / "readback-1179648.json").read_bytes())
        controls = {
            "native": "native-reference",
            "base": "million-build",
            "staged": "million-build",
            "first": "aligned-full",
            "extension": "million-extension",
        }
        for k, name in controls.items():
            self.assertEqual(result["sha256"][k], digest(CONTROLS / (name + ".json")))
        self.assertEqual(
            result["sha256"]["script"],
            digest(Path(__file__).with_name("history_readback.py")),
        )
        self.assertEqual(
            result["sealed_reader_sha256"],
            digest(Path(__file__).with_name("sealed_readback.py")),
        )
        extra = json.loads((CONTROLS / "million-extension.json").read_bytes())
        self.assertEqual(result["extension_end"], extra["suffix"])
        self.assertEqual(result["extension_end"], extra["reopened"])
        self.assertEqual(result["appended_tensor_digests"], len(extra["layers"]) * 2)
        self.assertEqual(result["append_only_bytes"], extra["append_kv_bytes"])
        self.assertEqual(result["append_only_range"], [8 * CONTEXT, 9 * CONTEXT])
        self.assertEqual(result["archive_ids"], 4194304)
        self.assertEqual(result["verified_through"], 9 * CONTEXT)
        self.assertEqual(result["staged_full_prefix"], 8 * CONTEXT)
        self.assertEqual(result["cumulative_digests"], 9 * LAYERS * 2)
        self.assertEqual(result["decoded_bytes"], 9 * CONTEXT * 28672)
        self.assertEqual(
            result["matched_block_ends"], [i * CONTEXT for i in range(1, 9)]
        )
        self.assertEqual(
            result["first_layer_prefixes"], [CONTEXT, 4 * CONTEXT, 8 * CONTEXT]
        )
