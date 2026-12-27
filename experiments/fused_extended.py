"""Compare two proposal policies with ordinary MLX generation on four prompts.

Run the stock control in a separate process. Both resident policies use the
same weights and prefix. The comparison opens the control only after every
token has been released and every output vector hashed.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from continuation_reference import EXTENDED_PROMPTS, EXTENDED_STEPS
from decode_reference import RUNS
from dense_reference import digest, fingerprint
from experiment import encode
from footprint import peak_bytes
from fused_repeat import signature
from fused_resident import FusedReader
from kv_benchmark import FIRST, LAST
from kv_rebuild import Session


def prompts(tok):
    for number, text in enumerate(EXTENDED_PROMPTS):
        ids = encode(tok, text)
        yield (
            ids,
            {
                "prompt": number,
                "prompt_tokens": len(ids),
                "prompt_sha256": sha256(
                    np.asarray(ids, dtype="<u4").tobytes()
                ).hexdigest(),
            },
        )


def stock(root):
    start = perf_counter()
    net = Session(mode="stock").open(root)
    setup = perf_counter() - start
    n = net.archive.size
    if n not in (FIRST, LAST):
        raise ValueError("Expected a benchmark prefix")
    cases = []
    for query, meta in prompts(net.tok):
        start = perf_counter()
        cache = net.start(query, EXTENDED_STEPS)
        ids, logits = [], []
        for i in range(EXTENDED_STEPS):
            y = net.forward(cache, query if not i else ids[-1:]).reshape(-1)
            ids.append(mx.argmax(y).item())
            logits.append(fingerprint(y))
            if not i:
                first = perf_counter() - start
        seconds = perf_counter() - start
        del cache
        cases.append(
            dict(
                meta,
                ids=ids,
                logits=logits,
                first_s=first,
                seconds=seconds,
                decode_tps=(EXTENDED_STEPS - 1) / (seconds - first),
            )
        )
        print("stock", n, meta["prompt"], round(seconds, 2), flush=True)
    peak = peak_bytes()
    src = RUNS / f"reader/parity-stock-{n}.json"
    anchor = json.loads(src.read_bytes())
    if (
        anchor["mode"] != "stock"
        or digest(root / "manifest.json") != anchor["manifest_sha256"]
        or any(
            cases[0][field] != anchor[field][:EXTENDED_STEPS]
            for field in ("ids", "logits")
        )
    ):
        raise ValueError("Stock result differs from the existing code control")
    return {
        "mode": "stock",
        "tokens": n,
        "setup_s": setup,
        "steps": EXTENDED_STEPS,
        "cases": cases,
        "manifest_sha256": anchor["manifest_sha256"],
        "peak_bytes": peak,
        "anchor_sha256": digest(src),
    }


def compare(root, control, layers):
    start = perf_counter()
    engine = FusedReader(root, layers)
    setup = perf_counter() - start
    n = engine.archive.size
    if n not in (FIRST, LAST):
        raise ValueError("Expected a benchmark prefix")
    before = engine.archive.bytes_read
    cases = []
    for query, meta in prompts(engine.tok):
        # Cross over which policy goes first on each query.
        first = (meta["prompt"] % 2 == 0) == (n == FIRST)
        for adaptive in (first, not first):
            emitted = []
            row = engine.generate(
                query,
                EXTENDED_STEPS,
                12 if adaptive else 5,
                adaptive=adaptive,
                on_tokens=emitted.extend,
                audit=True,
            )
            if row["ids"] != emitted:
                raise ValueError("Incorrect stream")
            cases.append({**meta, **row, "adaptive": adaptive})
            print(
                n,
                meta["prompt"],
                adaptive,
                len(row["rounds"]),
                round(row["decode_tps"], 2),
                flush=True,
            )
    peak = peak_bytes()
    if engine.archive.bytes_read != before:
        raise ValueError("Unexpected decode-time archive reads")
    ref = json.loads(control.read_bytes())
    if (
        ref["tokens"] != n
        or ref["mode"] != "stock"
        or ref["steps"] != EXTENDED_STEPS
        or len(ref["cases"]) != len(EXTENDED_PROMPTS)
        or ref["manifest_sha256"] != digest(root / "manifest.json")
        or ref["anchor_sha256"] != digest(RUNS / f"reader/parity-stock-{n}.json")
    ):
        raise ValueError("Different control")
    for case in cases:
        expected = ref["cases"][case["prompt"]]
        if any(
            case[k] != expected[k]
            for k in ("ids", "logits", "prompt", "prompt_tokens", "prompt_sha256")
        ):
            raise ValueError("Prediction or prompt mismatch")
        case["result_sha256"] = signature(case)
        # Keep one complete copy of the IDs and vocabulary digests in the control.
        del case["ids"], case["logits"]
    return {
        "mode": "paired_fused_decode",
        "tokens": n,
        "steps": EXTENDED_STEPS,
        "cases": cases,
        "packed_layers": layers,
        "setup_s": setup,
        "resident_kv_bytes": engine.kv_bytes,
        "post_setup_kv_reads": engine.archive.bytes_read - before,
        "peak_bytes": peak,
        "reference_sha256": digest(control),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--control",
        type=Path,
        help="Compare resident sessions with a previous stock run",
    )
    p.add_argument("--packed-layers", type=int)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a fresh output file")
    if (args.packed_layers is None) != (args.control is None):
        p.error("Pass both --control and --packed-layers to compare")
    mx.set_cache_limit(8 << 20)
    report = (
        compare(args.directory, args.control, args.packed_layers)
        if args.control
        else stock(args.directory)
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
