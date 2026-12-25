"""Check real staged reports and fail closed on broken links or mixed producers."""

import json
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dense_reference import QUESTIONS, digest
from history_readback import check_tensor, data
from reference_chain import check_link, lineage
from segmented_dense import bind_producer

HERE = Path(__file__).resolve().parents[1]
RUNS = HERE.parent / "runs" / "research"


def path(name):
    return RUNS / (name + ".json")


class QueryWidths:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[0] * (13, 12, 9)[QUESTIONS.index(text)])


class ReferenceTests(unittest.TestCase):
    def test_hashes_at_each_boundary_and_append(self):
        parts = [{"start": x} for x in (0, 2, 4)]

        def fetch(p, h):
            return (
                bytes([p["start"] + h * 100]) * 256
                + bytes([p["start"] + 1 + h * 100]) * 256
            )

        def hashed(items):
            return sha256(b"".join(bytes([i]) * 256 for i in items)).hexdigest()

        expected = [hashed([*range(n), *range(100, 100 + n)]) for n in (2, 4, 6)]
        append = (2, 3, hashed([2, 102]))
        check_tensor(parts, fetch, expected, append)
        for bad in ([3, 103], [2, 3, 102, 103], [102, 2]):
            with self.assertRaisesRegex(ValueError, "Appended"):
                check_tensor(parts, fetch, expected, (2, 3, hashed(bad)))
        with self.assertRaisesRegex(ValueError, "Cumulative"):
            check_tensor(parts, lambda part, h: fetch(part, 1 - h), expected, append)
        with self.assertRaisesRegex(ValueError, "Cumulative"):
            check_tensor(parts, fetch, [expected[0], expected[2], expected[2]], append)

    def test_readback_results(self):
        r = data(path("readback-786432"))
        self.assertEqual(r["sha256"]["script"], digest(HERE / "history_readback.py"))
        self.assertEqual(r["sha256"]["build"], digest(path("seg-786432")))
        self.assertIsNone(r["staged_full_prefix"])
        self.assertEqual(r["first_layer_prefixes"], [131072, 524288])
        self.assertEqual(r["cumulative_digests"], 6 * 28 * 2)
        self.assertEqual(r["append_only_bytes"], 4096 * 28672)
        self.assertEqual(r["decoded_bytes"], 786432 * 28672)
        self.assertEqual(r["matched_block_ends"], [131072 * i for i in range(1, 7)])

    def test_producer_migration_and_resume(self):
        state = {"reports": [{"layers": [{}, {}]}], "current": {"results": [{}]}}
        bind_producer(state)
        pin = state["producer"]
        self.assertEqual(pin["legacy_layer_steps"], 3)
        state["current"]["results"].append({"producer_sha256": pin["sha256"]})
        bind_producer(state)
        with (
            patch(
                "segmented_dense.implementation",
                return_value={"sources": {"x": "changed"}},
            ),
            self.assertRaisesRegex(ValueError, "producer"),
        ):
            bind_producer(state)
        with (
            patch.dict("os.environ", {"MLX_SDPA_BLOCKS": "different"}),
            self.assertRaisesRegex(ValueError, "producer"),
        ):
            bind_producer(state)
        state["current"]["results"].append({})
        with self.assertRaisesRegex(ValueError, "producer"):
            bind_producer(state)

    def test_chain_is_bound_to_inputs(self):
        v = data(path("chain-verify"))
        self.assertEqual(v["script"], digest(HERE / "reference_chain.py"))
        self.assertEqual(v["root"], digest(path("stock-1024")))
        self.assertEqual(v["fresh"]["suffix_and_private_values"], (1024 + 43) * 1536)
        self.assertEqual(v["stock"]["reference"], digest(path("chain-stock")))
        self.assertEqual(v["stock"]["logits"], 151936 * 12)
        a, b = v["links"]
        self.assertEqual(
            (a["from"], a["to"], b["from"], b["to"]), (1024, 2048, 2048, 3072)
        )
        for key, name in (
            ("audit", "budget-anchored"),
            ("build", "budget-check"),
            ("probe", "budget-probe"),
        ):
            self.assertEqual(a[key], digest(path(name)))
        for key, name in (
            ("audit", "chain-tail"),
            ("build", "chain-build"),
            ("probe", "chain-probe"),
        ):
            self.assertEqual(b[key], digest(path(name)))
        ref = data(path("chain-tail"))
        build = data(path("chain-build"))
        probe = data(path("chain-probe"))
        tag = build["producer"]["sha256"]
        self.assertEqual(
            tag,
            sha256(
                json.dumps(build["producer"]["implementation"], sort_keys=True).encode()
            ).hexdigest(),
        )
        self.assertEqual(
            [r.get("producer_sha256") for s in build["segments"] for r in s["layers"]],
            [tag] * 84,
        )
        prior = lineage(data(path("budget-check")))

        def check(r=ref, p=prior, anchor=a["audit"]):
            check_link(
                r,
                build,
                probe,
                build["identity"],
                v["context"],
                QueryWidths(),
                2048,
                p,
                anchor,
                b["build"],
                b["probe"],
            )

        check()
        for diff in (
            {"implementation": {}},
            {"passed": False},
            {"anchor_tokens": 1024},
            {"independently_computed_rows": 2048},
            {"context": {}},
            {"layer_sha256": ref["layer_sha256"][:-1]},
            {"probe_sha256": "0" * 64},
        ):
            with self.assertRaisesRegex(ValueError, "chain"):
                check({**ref, **diff})
        changed = deepcopy(prior)
        changed[1024][0][3][1] = "1" * 64
        with self.assertRaisesRegex(ValueError, "chain"):
            check(p=changed)
        with self.assertRaisesRegex(ValueError, "chain"):
            check(anchor=digest(path("budget-ref")))
        invalid = deepcopy(ref)
        invalid["branches"][0]["scores"][0]["logits_sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "Mismatch"):
            check(invalid)
