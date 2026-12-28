"""Evidence, numerical and file-boundary tests for Qwen4 reply rewind."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .rewind_report import (
    ROOT,
    audit,
    audit_controls,
    audit_layouts,
    audit_stage,
    suite,
)

try:
    import mlx.core as mx
    from mlx import nn

    from . import rewind
except ImportError:
    mx = None


EVIDENCE = ROOT.parents[1] / "research" / "rewind"


class RewindEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.report, self.control, self.layout = (
            json.loads((EVIDENCE / f"coding-{name}.json").read_bytes())
            for name in ("report", "control", "layout")
        )

    def test_bound_to_reference(self):
        rows = list(suite(EVIDENCE))
        self.assertEqual([r["cuts"] for r in rows], [128, 160, 269])
        self.assertEqual(sum(r["distinct_next"] for r in rows), 554)
        self.assertEqual(sum(r["prediction_checks"] for r in rows), 617)
        self.assertEqual(sum(r["branch_checks"] for r in rows), 24)
        self.assertTrue(all(r["batch32_changed"] == 101 for r in rows))
        self.assertTrue(all(r["input_log_bytes_per_step"] == 122880 for r in rows))

    def test_export(self):
        rows = list(suite(EVIDENCE))
        self.assertEqual(sum(r["export_checks"] for r in rows), 24)
        stage = json.loads((EVIDENCE / "stages.json").read_bytes())["coding"]
        for k in ("stored_ids", "cut", "payload_bytes", "tensors_matched"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                audit_stage(self.report, {**stage, k: stage[k] + 1})
        stage["continuation"]["prediction_sha256"] = "a" * 64
        with self.assertRaises(ValueError):
            audit_stage(self.report, stage)

    def test_wrong_evidence(self):
        for key in (
            "state_tensors_matched",
            "anchor",
            "steps",
            "prefix",
            "turn",
            "tape_bytes",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit({**self.report, key: 0 if self.report[key] else 1})
        for key in ("checked_predictions_sha256", "reference_sha256", "prefix_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit({**self.report, key: "0" * 64})
        for key in ("predictions_matched_by_cut", "restore_seconds_by_cut"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit({**self.report, key: self.report[key][:-1]})
        self.report["payload_bytes"]["x"] += 1
        with self.assertRaises(ValueError):
            audit(self.report)

    def test_controls_required(self):
        for key, value in (
            ("changed_logits", False),
            ("restored_sha256", "0" * 64),
            ("cut", 0),
            ("tensors_matched", 101),
        ):
            r = copy.deepcopy(self.report)
            r["alternate_branch"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit(r)
        self.report["ordinary_batch_changed_recurrent_tensors"] = 0
        with self.assertRaises(ValueError):
            audit(self.report)

    def test_serial_baseline_must_be_exact(self):
        for key, value in (
            ("changed_tensors", [1]),
            ("hidden_sha256", "0" * 64),
            ("seconds", float("nan")),
            ("expert_file_bytes", 0),
        ):
            control = copy.deepcopy(self.control)
            control["known_1"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit_controls(self.report, control)

    def test_wrong_log_or_cost(self):
        for fn, extra in ((audit_layouts, self.layout), (audit_controls, self.control)):
            with self.assertRaises(ValueError):
                fn(self.report, {**extra, "tape_sha256": "a" * 64})
        with self.assertRaises(ValueError):
            audit_layouts(self.report, {**self.layout, "preconv_cuts_checked": 1})
        self.layout["log_bytes"]["kernel_inputs"] -= 1
        with self.assertRaises(ValueError):
            audit_layouts(self.report, self.layout)


@unittest.skipIf(mx is None, "Requires pinned Qwen4 MLX runtime")
class RewindRuntimeTest(unittest.TestCase):
    def test_pending_exactly_once(self):
        from .rewind_chat import branch_inputs

        tape = SimpleNamespace(
            ids=[60, 1, 2, 3, 4, 248046], anchor=4098, prefix=4096, length=3
        )
        enc = SimpleNamespace(encode_ordinary=lambda s: [12, 18] if s else [])
        self.assertEqual(branch_inputs(tape, 1, enc, None, None), ([60, 1, 2], [3]))
        self.assertEqual(
            branch_inputs(tape, 1, enc, None, "new"), ([60, 1, 2], [12, 18])
        )
        self.assertEqual(
            branch_inputs(tape, 1, enc, "another", None)[1][:2], [3, 248046]
        )
        self.assertEqual(branch_inputs(tape, 3, enc, "another", None)[1][0], 248046)
        with self.assertRaisesRegex(ValueError, "Reply ended"):
            branch_inputs(tape, 3, enc, None, None)
        with self.assertRaisesRegex(ValueError, "Empty"):
            branch_inputs(tape, 2, enc, None, "")
        with self.assertRaisesRegex(ValueError, "existing"):
            branch_inputs(tape, 4, enc, None, None)

    def test_cli_boundaries(self):
        from .rewind_chat import parse

        base = ["--model", "M", "--from", "old", "--after", "0"]
        self.assertEqual(parse(base).after, 0)
        for args in (
            ["--output", "."],
            ["--export-live"],
            ["--at", "131072"],
            ["--root", "P", "--at", "524288", "--output", "new", "--export-live"],
            ["--prompt", "p", "--replace", "r"],
            ["--limit", "0"],
        ):
            with (
                self.subTest(args=args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse(base + args)

    def test_bad_digest_before_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad"
            p.write_bytes(b"invalid file")
            with self.assertRaisesRegex(ValueError, "checksum"):
                rewind.Tape.load(None, p, "f" * 64)

    def test_refuse_wrong_range(self):
        tape = object.__new__(rewind.Tape)
        tape.length = 16
        for value in (-1, True, 1.0, 17):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "outside"),
            ):
                tape.restore(None, value)

    def test_bind_file_to_local_build_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = rewind.report_path(root, 4096)
            report.write_bytes(b"build one")
            history = SimpleNamespace(root=root, n=4096)
            tape = object.__new__(rewind.Tape)
            tape.history = history
            tape.anchor = 4100
            tape.tensors = {"ids": mx.array([1, 2, 3, 4, 5, 6])}
            path = root / "rewrite.safetensors"
            checksum = tape.save(path)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                tape.save(path)
            report.write_bytes(b"build two")
            with self.assertRaisesRegex(ValueError, "another checkpoint"):
                rewind.Tape.load(history, path, checksum)

    def test_capture_restores_module_on_exception(self):
        net = SimpleNamespace(
            model=SimpleNamespace(
                layers=[SimpleNamespace(linear_attn=object()) for _ in range(40)]
            )
        )
        old = [l.linear_attn for l in net.model.layers]
        r = object.__new__(rewind.Recorder)
        r.rows = {i: [] for i in rewind.GDN}
        with self.assertRaisesRegex(ValueError, "singleton"), r.observe(net):
            net.model.layers[0].linear_attn(mx.zeros((1, 2, 2048)))
        self.assertEqual(old, [l.linear_attn for l in net.model.layers])

    def test_bf16_tail_projection(self):
        if mx.device_info()["architecture"] != "applegpu_g17g":
            self.skipTest("Projection test is pinned to the M5")
        mx.random.seed(7189)
        linear = nn.Linear(2048, 32, bias=False)
        linear.set_dtype(mx.bfloat16)
        linear = nn.QuantizedLinear.from_linear(linear, group_size=64, bits=8)
        x = mx.random.normal((1, 17, 2048)).astype(mx.bfloat16)
        ref = mx.concatenate([linear(x[:, i : i + 1]) for i in range(17)], axis=1)
        for n in (1, 3, 7, 8, 9, 13, 16, 17):
            y = rewind._project(linear, x[:, :n])
            self.assertTrue(
                mx.array_equal(y.view(mx.uint16), ref[:, :n].view(mx.uint16)).item()
            )
