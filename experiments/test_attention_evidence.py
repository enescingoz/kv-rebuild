"""Synthetic extensions of the saved anchor. No model, weights or packed KV needed."""

import json
import tempfile
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import attention_evidence as gate
from attention_evidence import (
    BASE,
    FULL,
    NATIVE,
    ROW,
    RUNS,
    STEP,
    digest,
    read,
    source_hash,
)

FIRST = BASE + STEP
TIMING = "450.00 real 20.00 user 20.00 sys\n2000000000 peak memory footprint\n"


def dump(folder, name, doc):
    path = folder / (name + ".json")
    path.write_text(json.dumps(doc))
    (folder / (name + ".time")).write_text(TIMING)
    return digest(path)


def fixture(folder, through=FIRST):
    """Exercise the real chain geometry using copied 1M records as stand-ins."""
    for kind in ("json", "time"):
        name = f"inputs-{FULL}.{kind}"
        (folder / name).write_bytes((RUNS / "research" / name).read_bytes())
    anchor = folder / "seg-1048576.json"
    build = read(anchor if anchor.exists() else RUNS / "research/seg-1048576.json")
    probe = read(RUNS / "research/probe-1048576-after.json")
    native = build["reference_sha256"]
    parent = gate.ROOT
    links = []
    for n in range(FIRST, through + 1, STEP):
        size, ids, tape = gate.PREFIXES[n]
        build["identity"].update(
            tokens=n,
            input_sha256=ids,
            tape_sha256=tape,
            tape_bytes=size,
            kv_bytes=n * ROW,
        )
        build.update(tokens_verified=n, resumed_after=n - STEP, last_process_s=400)
        build["packed_bytes"] += 5_000_000_000
        build["manifest_bytes"] += 1000
        for end in (n - NATIVE, n):
            segment = deepcopy(build["segments"][-1])
            segment["end"] = end
            for i, layer in enumerate(segment["layers"]):
                layer["kv_sha256"] = [
                    sha256(f"{end}:{i}:{k}".encode()).hexdigest() for k in ("k", "v")
                ]
            build["segments"].append(segment)
        build["manifest_sha256"] = sha256(str(n).encode()).hexdigest()
        b = dump(folder, f"seg-{n}", build)
        if n in gate.READBACKS:
            disk = read(RUNS / f"research/readback-{FIRST}.json")
            disk["sha256"].update(build=b, manifest=build["manifest_sha256"])
            disk.update(
                verified_through=n,
                packed_bytes=build["packed_bytes"],
                decoded_bytes=n * ROW,
                cumulative_digests=56 * (n // NATIVE),
                first_layer_prefixes=[
                    k for k in (NATIVE, 4 * NATIVE, BASE, 2 * BASE, FULL) if k <= n
                ],
            )
            dump(folder, f"readback-{n}", disk)
        probe.update(build_sha256=b, identity=build["identity"])
        probe["suffix"].update(
            prefix=n - 512,
            read_bytes=(n - 512) * ROW,
            packed_bytes_read=build["packed_bytes"],
        )
        for branch in probe["branches"]:
            branch.update(
                prefix=n,
                read_bytes=4 * n * ROW,
                packed_bytes_read=4 * build["packed_bytes"],
            )
        p = dump(folder, f"probe-{n}-after", probe)
        audit = {
            "method": "stock_layer_audit",
            "context": gate.CONTEXT,
            "passed": True,
            "implementation": {
                k: source_hash(k)
                for k in (
                    "streamed_reference",
                    "full_reference",
                    "reference_checkpoint",
                )
            },
            "identity": build["identity"],
            "anchor_sha256": parent,
            "anchor_tokens": n - STEP,
            "extrapolated": True,
            "independently_computed_rows": STEP,
            "build_sha256": b,
            "probe_sha256": p,
            "layer_sha256": gate.pairs(build["segments"][-1]),
            "layer_seconds": [1.0] * 28,
            "last": build["segments"][-1]["last"],
            "predictions": 12,
            "branches": probe["branches"],
            "hidden_file_sha256": "1" * 64,
            "bytes_per_checkpoint": (STEP + 43) * 3072,
            "row_storage": "disk",
            "direct_buffer": True,
        }
        parent = dump(folder, f"audit-{n}", audit)
        hidden = {
            "sha256": {
                "build": b,
                "reference": parent,
                "native": native,
                "checkpoint": "1" * 64,
                "script": source_hash("hidden_audit"),
            },
            "tokens": n,
            "anchor": n - STEP,
            "raw_final_ranges": [[n - STEP, n - NATIVE], [n - NATIVE, n]],
            "raw_final_rows": STEP,
            "branch_rows_excluded": 43,
            "normalized_block_ends": [n - NATIVE, n],
            "normalized_values": 2 * 512 * 1536,
            "logits": 2 * 151936,
        }
        dump(folder, f"hidden-{n}", hidden)
        links.append(
            {
                "from": n - STEP,
                "to": n,
                "layers": 28,
                "predictions": 12,
                "build": b,
                "probe": p,
                "audit": parent,
            }
        )
        dump(
            folder,
            f"chain-{n}",
            {
                "script": source_hash("reference_chain"),
                "root": gate.ROOT,
                "root_tokens": BASE,
                "context": gate.CONTEXT,
                "links": links,
            },
        )


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.probe = f"probe-{FIRST}-after"

    def test_all_links_and_prior_attempts(self):
        fixture(self.folder, FULL)
        extra = self.folder / (self.probe + ".123.time")
        extra.write_text(TIMING.replace("2000000000", "4100000000"))
        (self.folder / f"audit-{FULL}.time").write_text(
            TIMING.replace("2000000000", "6100000000")
        )
        result = gate.verify(self.folder, FULL)
        self.assertTrue(result["full_4m_reader_passed"])
        self.assertTrue(result["build_measurements_consistent"])
        self.assertEqual(len(result["boundaries"]), 12)
        self.assertEqual(result["boundaries"][-1]["readback_digests"], 1792)
        self.assertEqual(
            result["boundaries"][-1]["logical_branch_reads_bytes"], 12 * 120259084288
        )
        self.assertEqual(
            result["processes"]["query"]["observed_peak_bytes"], 4100000000
        )
        self.assertEqual(
            result["processes"]["validation"]["observed_peak_bytes"], 6100000000
        )
        self.assertEqual(result["processes"]["query"]["recorded_real_s"], 13 * 450)
        for text in ("", TIMING * 2, TIMING.replace("2000000000", "5000000000")):
            extra.write_text(text)
            self.assertFalse(gate.verify(self.folder, FULL)["full_4m_reader_passed"])
        extra.unlink()
        (self.folder / (self.probe + ".time")).unlink()
        self.assertFalse(gate.verify(self.folder, FULL)["full_4m_reader_passed"])

    def test_conflicting_build_clocks_do_not_change_reader_measurements(self):
        fixture(self.folder)
        (self.folder / f"seg-{FIRST}.time").write_text(
            "1.00 real\n5000 peak memory footprint\n"
        )
        report = gate.verify(self.folder, FIRST)
        self.assertTrue(report["timing_files_complete"])
        self.assertFalse(report["build_measurements_consistent"])
        self.assertEqual(report["build_measurement_conflicts"], [FIRST])
        self.assertIsNone(report["processes"]["build"]["recorded_real_s"])
        self.assertGreater(report["processes"]["build"]["observed_peak_bytes"], 5000)
        self.assertTrue(report["reader_passed"])
        (self.folder / (self.probe + ".time")).write_text(
            "1.00 real\n2000000000 peak memory footprint\n"
        )
        with self.assertRaisesRegex(ValueError, "excludes recorded work"):
            gate.verify(self.folder, FIRST)

    def test_intermediate_and_legacy(self):
        fixture(self.folder)
        (self.folder / "seg-1048576.123.time").write_text("")
        row = gate.verify(self.folder, FIRST)
        self.assertTrue(row["reader_passed"])
        self.assertFalse(row["full_4m_reader_passed"])
        self.assertEqual(row["independent_rows_after_anchor"], STEP)
        self.assertEqual(row["archive_ids_verified"], FULL)
        with self.assertRaises(ValueError):
            gate.verify(self.folder, FIRST + NATIVE)
        with self.assertRaises(FileNotFoundError):
            gate.verify(self.folder, FULL)
        path = self.folder / f"inputs-{FULL}.json"
        wrong = read(path)
        wrong["matched_ids"] -= 1
        path.write_text(json.dumps(wrong))
        with self.assertRaisesRegex(ValueError, "input archive"):
            gate.verify(self.folder, FIRST)

    def test_regenerated_anchor(self):
        built = read(RUNS / "research/seg-1048576.json")
        prefix = read(RUNS / "research/prefix-audit-1048576.json")
        built["segments"][0]["layers"][0]["seconds"] += 1
        fingerprint = dump(self.folder, "seg-1048576", built)
        prefix["prefixes"][0]["build_sha256"] = fingerprint
        dump(self.folder, "prefix-audit-1048576", prefix)
        fixture(self.folder)
        self.assertTrue(gate.verify(self.folder, FIRST)["reader_passed"])
        prefix["prefixes"][0]["build_sha256"] = gate.SEGMENTED
        dump(self.folder, "prefix-audit-1048576", prefix)
        with self.assertRaisesRegex(ValueError, "anchor"):
            gate.verify(self.folder, FIRST)

    def test_cross_run_prediction_digest(self):
        fixture(self.folder)
        original = read(self.folder / f"audit-{FIRST}.json")
        other = read(RUNS / "research/probe-786432-after.json")
        for field in ("hidden_sha256", "logits_sha256"):
            with self.subTest(field=field):
                mixed = deepcopy(original)
                score = mixed["branches"][1]["scores"][2]
                stale = other["branches"][1]["scores"][2][field]
                self.assertNotEqual(score[field], stale)
                # Keep the greedy ID and all other scores intact. The score
                # comparison must fail before checking downstream report hashes.
                score[field] = stale
                dump(self.folder, f"audit-{FIRST}", mixed)
                with self.assertRaisesRegex(ValueError, "Incomplete comparison"):
                    gate.verify(self.folder, FIRST)

    def test_runner_receipt(self):
        fixture(self.folder, FIRST + STEP)
        target = self.folder / (self.probe + "." + "a" * 32 + ".time")
        (self.folder / (self.probe + ".time")).rename(target)
        proof = {
            "time": target.name,
            "source": source_hash("packed_probe"),
            "timing": digest(target),
            "result": digest(self.folder / (self.probe + ".json")),
        }
        (self.folder / (self.probe + ".receipt")).write_text(json.dumps(proof))
        self.assertTrue(gate.verify(self.folder, FIRST)["reader_passed"])
        receipt = self.folder / (self.probe + ".receipt")
        stale = dict(proof, result=digest(RUNS / "research/probe-1048576-after.json"))
        receipt.write_text(json.dumps(stale))
        with self.assertRaisesRegex(ValueError, "Invalid receipt"):
            gate.verify(self.folder, FIRST + STEP)
        receipt.write_text(json.dumps(proof))
        target.write_text(TIMING + "\n")
        with self.assertRaisesRegex(ValueError, "Timing changed"):
            gate.verify(self.folder, FIRST)

    def test_invalid_intermediate(self):
        fixture(self.folder, FIRST + STEP)
        for name, edit in [
            (f"readback-{FIRST}", lambda r: r.update(cumulative_digests=559)),
            (f"readback-{FIRST}", lambda r: r["sha256"].update(manifest="0" * 64)),
            (
                f"seg-{FIRST}",
                lambda r: r["segments"][-2]["layers"][0].update(
                    kv_sha256=r["segments"][0]["layers"][0]["kv_sha256"]
                ),
            ),
            (f"seg-{FIRST}", lambda r: r["identity"].update(input_sha256="0" * 64)),
            (f"seg-{FIRST + STEP}", lambda r: r["segments"][-3].update(last={})),
            (self.probe, lambda r: r.update(resident=True)),
            (self.probe, lambda r: r.update(prefetch=True)),
            (self.probe, lambda r: r["branches"][0].update(read_bytes=4)),
            (self.probe, lambda r: r["branches"][1].update(packed_bytes_read=4)),
            (self.probe, lambda r: r["branches"][2].update(prefix=FIRST - 512)),
            (f"audit-{FIRST}", lambda r: r["context"].update(rope_theta=10000)),
            (f"audit-{FIRST}", lambda r: r["layer_sha256"][25].reverse()),
            (
                f"audit-{FIRST}",
                lambda r: r["branches"][0]["scores"][0].update(token=-1),
            ),
            (
                f"audit-{FIRST}",
                lambda r: r["branches"][2]["scores"][3].update(logits_sha256="f" * 64),
            ),
            (
                f"audit-{FIRST}",
                lambda r: r["branches"][1]["scores"][1].update(hidden_sha256="0" * 64),
            ),
            (f"hidden-{FIRST}", lambda r: r.update(raw_final_ranges=[])),
            (f"hidden-{FIRST}", lambda r: r["sha256"].update(checkpoint="2" * 64)),
            (f"chain-{FIRST + STEP}", lambda r: r["links"].pop(0)),
            (f"audit-{FIRST + STEP}", lambda r: r.update(anchor_sha256=gate.ROOT)),
        ]:
            with self.subTest(name=name, change=edit):
                original = read(self.folder / (name + ".json"))
                changed = deepcopy(original)
                edit(changed)
                dump(self.folder, name, changed)
                with self.assertRaises(ValueError):
                    gate.verify(self.folder, FIRST + STEP)
                dump(self.folder, name, original)


if __name__ == "__main__":
    unittest.main()
