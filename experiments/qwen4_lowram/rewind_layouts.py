"""Compare three exact recovery logs locally on the same Qwen4 decoder rows.

All timings cover the 30 GDN window and matrix pairs only. Construct the logs
before timing. The projected log includes a final convolution packet for one
preselected endpoint. Pre-convolution and input logs allow any earlier cut.
"""

import argparse
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
from mlx import nn
from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta, gated_delta_kernel

from footprint import peak_bytes

from .history import save_json, sha
from .rewind import GDN, Tape, _project, transition
from .rewind_report import REFERENCES, ROOT
from .weights import Store, digest, lang


def load_transition(st, i):
    """Skip expert, attention, PLE, embedding, mixer and readout weights."""
    layer = lang.Qwen4ExpGatedDeltaNet(st.c)
    prefix = f"model.layers.{i}.linear_attn."
    core = SimpleNamespace()
    for name in ("in_proj_qkv", "in_proj_a", "in_proj_b", "conv1d"):
        setattr(core, name, st.component(prefix + name, getattr(layer, name)))
    for name in ("A_log", "dt_bias"):
        setattr(core, name, st.tensor("language_model." + prefix + name))
    return core


def project_log(layer, x, initial):
    qkv, a, b = (
        _project(proj, x)
        for proj in (layer.in_proj_qkv, layer.in_proj_a, layer.in_proj_b)
    )
    window = mx.concatenate([initial, qkv], axis=1)
    conv = nn.silu(layer.conv1d(window))
    _, k, v = mx.split(conv, [2048, 4096], axis=-1)
    k = k.reshape(1, -1, 16, 128)
    k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True) + 1e-6)
    g, beta = _compute_g_beta(layer.A_log, a, b, layer.dt_bias)
    packet = (
        k,
        mx.contiguous(v.reshape(1, -1, 32, 128)),
        g,
        beta,
        mx.contiguous(window[:, -3:]),
    )
    mx.eval(packet, qkv, a, b)
    return (qkv, a, b), packet


def measure(tape, observed, st):
    d = tape.tensors
    n = tape.length
    start = time.perf_counter()
    kernels = {i: load_transition(st, i) for i in GDN}
    mx.eval([(l.A_log, l.dt_bias) for l in kernels.values()])
    weight_seconds = time.perf_counter() - start
    before, projected = {}, {}
    for i in GDN:
        before[i], projected[i] = project_log(
            kernels[i], d[f"x.{i}"], d[f"anchor.{i}.0"]
        )
    sizes = {
        "layer_inputs": sum(d[f"x.{i}"].nbytes for i in GDN),
        "preconv": sum(t.nbytes for row in before.values() for t in row),
        "kernel_inputs": sum(t.nbytes for row in projected.values() for t in row[:-1]),
        "final_windows": sum(row[-1].nbytes for row in projected.values()),
    }

    def recover(mode, cut):
        results = []
        for i in GDN:
            layer = kernels[i]
            seed = d[f"anchor.{i}.1"]
            if mode == "projected":
                if cut != n:
                    raise ValueError("Projected log needs a fresh final packet")
                k, v, g, beta, last = projected[i]
                _, state = gated_delta_kernel(k, k, v, g, beta, seed)
            else:
                x = d[f"x.{i}"][:, :cut]
                initial = d[f"anchor.{i}.0"]
                if mode == "inputs":
                    last, state = transition(layer, x, initial, seed)
                else:
                    rows = iter(before[i])

                    def replay(_layer, _x, rows=rows):
                        return next(rows)[:, :cut]

                    last, state = transition(layer, x, initial, seed, project=replay)
            results.extend([last, state])
        mx.eval(results)
        return results

    def check(rows, cut):
        expected = observed["states"][cut]
        # PLE and the two history IDs follow the second recurrent pair.
        reference = expected[:4] + expected[6:62]
        if [digest(x) for x in rows] != reference:
            raise ArithmeticError(f"Recurrent endpoint mismatch at {cut}")

    modes = ("inputs", "preconv", "projected")
    for m in modes:
        check(recover(m, n), n)
    times = {m: [] for m in modes}
    for j in range(6):
        order = modes[j % 3 :] + modes[: j % 3]
        if j >= 3:
            order = order[::-1]
        for m in order:
            start = time.perf_counter()
            rows = recover(m, n)
            times[m].append(time.perf_counter() - start)
            check(rows, n)
            del rows
    # Validate the pre-convolution control at every interior point. The
    # input log is checked independently at all points by rewind_probe.
    for cut in range(1, n):
        check(recover("preconv", cut), cut)
    return {
        "log_bytes": sizes,
        "weight_bytes": st.read,
        "weight_seconds": weight_seconds,
        "times": times,
        "preconv_cuts_checked": n,
        "endpoint_checks_per_layout": 7,
        "tensors_per_check": 60,
        "process_peak_bytes": peak_bytes(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--case", choices=REFERENCES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists():
        parser.error("Choose a new output")
    mx.set_cache_limit(64 << 20)
    folder = args.work / args.case
    observed = json.loads((folder / "observed.json").read_bytes())
    ref = json.loads((ROOT / REFERENCES[args.case]).read_bytes())
    history = SimpleNamespace(root=args.root, n=ref["prefix"])
    tape = Tape.load(history, folder / "reply.safetensors", observed["checksum"])
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(args.model, tmp)
        try:
            result = measure(tape, observed, store)
        finally:
            store.close()
    result.update(
        case=args.case,
        tape_sha256=observed["checksum"],
        state_hashes_sha256=sha(json.dumps(observed["states"]).encode()),
        steps=tape.length,
    )
    print(
        args.case,
        result["log_bytes"],
        {m: round(statistics.median(t) * 1e3, 2) for m, t in result["times"].items()},
        flush=True,
    )
    save_json(args.output, result)


if __name__ == "__main__":
    main()
