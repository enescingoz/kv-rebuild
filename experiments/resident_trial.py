"""Check lossless Metal expansion against a separate stock Qwen process."""

import argparse
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from dense_reference import digest, fingerprint
from experiment import encode
from footprint import peak_bytes
from kv_benchmark import FIRST, LAST, SEED, SPEED, controls, fixture
from kv_rebuild import Session
from resident_kv import FILE


def run(root, mode, n):
    mx.set_cache_limit((145 if mode == "resident" else 16) << 20)
    start = perf_counter()
    s = Session(mode=mode)
    loaded = perf_counter()
    s.open(root)
    opened = perf_counter()
    ids, probes = fixture(s.tok, n, SEED)
    if not np.array_equal(ids, s.ids):
        raise ValueError("Prefix mismatch")
    before = s.archive.bytes_read
    # Compare every logit, including on prompts with missing and updated facts.
    t = perf_counter()
    prompt = encode(s.tok, SPEED)
    cache = s.start(prompt, 256)
    tokens, hashes, times = [], [], []
    for _ in range(256):
        z = s.forward(cache, tokens[-1:] or prompt)
        tokens.append(mx.argmax(z).item())
        hashes.append(fingerprint(z))
        times.append(perf_counter() - t)
    peak_decode = peak_bytes()
    print(
        n,
        mode,
        "decode",
        peak_decode,
        times[0],
        255 / (times[-1] - times[0]),
        flush=True,
    )
    answers = []
    for kind, q, target in probes + list(controls(s.tok, n, SEED)):
        scores = s.forward(s.start(q, 1), q)
        answers.append(
            {
                "kind": kind,
                "prompt_sha256": sha256(
                    np.asarray(q, dtype="<u4").tobytes()
                ).hexdigest(),
                "expected": target,
                "token": mx.argmax(scores).item(),
                "logits": fingerprint(scores),
            }
        )
    return {
        "mode": mode,
        "tokens": n,
        "manifest_sha256": digest(root / "manifest.json"),
        "input_sha256": sha256(ids.tobytes()).hexdigest(),
        "model_s": loaded - start,
        "open_s": opened - loaded,
        "kv_bytes": n * 28672,
        "packed_bytes": (root / FILE).stat().st_size if mode == "resident" else 0,
        "setup_kv_reads": n * 28672 + before,
        "post_setup_kv_reads": s.archive.bytes_read - before,
        "peak_decode": peak_decode,
        "peak_bytes": peak_bytes(),
        "first_s": times[0],
        "seconds": times[-1],
        "decode_tps": 255 / (times[-1] - times[0]),
        "step_p95_s": float(np.percentile(np.diff(times), 95)),
        "ids": tokens,
        "logits": hashes,
        "answers": answers,
    }


def compare(stock, trial):
    if stock["mode"] != "stock" or trial["mode"] != "resident":
        raise ValueError("Expected stock and resident")
    n = stock["tokens"]
    if (
        n not in (FIRST, LAST)
        or len(stock["answers"]) != (80 if n == FIRST else 128)
        or len(stock["ids"]) != 256
        or len(stock["logits"]) != 256
    ):
        raise ValueError("Incomplete trial")
    for key in (
        "tokens",
        "manifest_sha256",
        "input_sha256",
        "ids",
        "logits",
        "answers",
    ):
        if stock[key] != trial[key]:
            raise ValueError("Mismatch in " + key)
    return {
        "parity": True,
        "peak": trial["peak_bytes"] < 5e9,
        "latency": trial["first_s"] < 2,
        "throughput": trial["decode_tps"] >= 10,
        "reads": trial["post_setup_kv_reads"] == 0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--worker", choices=["stock", "resident"])
    p.add_argument("--tokens", choices=[FIRST, LAST], type=int, default=FIRST)
    args = p.parse_args()
    if args.worker:
        root = args.directory / f"{args.tokens}-{SEED}"
        report = run(root / "session", args.worker, args.tokens)
        (root / f"parity-{args.worker}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        return
    for n in (FIRST, LAST):
        root = args.directory / f"{n}-{SEED}"
        root.mkdir(parents=True, exist_ok=True)
        session = root / "session"
        if not session.exists():
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("kv_benchmark.py")),
                    str(root),
                    "build",
                    str(n),
                    "256",
                    str(SEED),
                ],
                check=True,
            )
        if not (session / FILE).exists():
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("kv_rebuild.py")),
                    "pack",
                    str(session),
                ],
                check=True,
            )
        reports = []
        for mode in ("stock", "resident"):
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    str(args.directory),
                    "--worker",
                    mode,
                    "--tokens",
                    str(n),
                ],
                check=True,
            )
            reports.append(json.loads((root / f"parity-{mode}.json").read_bytes()))
        print(n, compare(*reports), flush=True)


if __name__ == "__main__":
    main()
