"""Compare causal fused decode and the prompt controls with a stock MLX run."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from decode_reference import RUNS
from dense_reference import digest, fingerprint
from experiment import encode
from footprint import peak_bytes
from fused_resident import FusedReader
from kv_benchmark import FIRST, LAST, SEED, SPEED, controls, fixture
from native import BYTES_PER_POSITION, LAYERS
from resident_kv import FILE


def trial(root, packed_layers, depth):
    mx.set_cache_limit(8 << 20)
    start = perf_counter()
    reader = FusedReader(root, packed_layers)
    setup = perf_counter() - start
    n = reader.archive.size
    if n not in (FIRST, LAST):
        raise ValueError("Use the 65K or 130K parity fixture")
    ids, probes = fixture(reader.tok, n, SEED)
    if not np.array_equal(ids, reader.index.ids):
        raise ValueError("Prefix mismatch")
    before = reader.archive.bytes_read
    released = []
    result = reader.generate(
        encode(reader.tok, SPEED), 256, depth, audit=True, on_tokens=released.extend
    )
    if released != result["ids"]:
        raise ValueError("Incorrect tokens emitted")
    peak_decode = peak_bytes()
    print(
        n,
        packed_layers,
        len(result["rounds"]),
        round(result["decode_tps"], 3),
        peak_decode,
        flush=True,
    )
    answers = []
    for kind, q, target in probes + list(controls(reader.tok, n, SEED)):
        _, scores = reader.prompt(q)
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
        **result,
        "mode": "fused_resident",
        "tokens": n,
        "manifest_sha256": digest(root / "manifest.json"),
        "input_sha256": sha256(ids.tobytes()).hexdigest(),
        "setup_s": setup,
        "kv_bytes": n * BYTES_PER_POSITION,
        "packed_file_bytes": (root / FILE).stat().st_size if packed_layers else 0,
        "packed_layers": packed_layers,
        "resident_kv_bytes": reader.kv_bytes,
        "post_setup_kv_reads": reader.archive.bytes_read - before,
        "peak_decode": peak_decode,
        "peak_bytes": peak_bytes(),
        "answers": answers,
    }


def run(root, output, packed_layers, depth):
    if output.exists():
        raise FileExistsError(output)
    result = trial(root, packed_layers, depth)
    # The generator has already returned before opening the independent answers.
    src = RUNS / f"reader/parity-stock-{result['tokens']}.json"
    reference = json.loads(src.read_bytes())
    for key in (
        "tokens",
        "input_sha256",
        "manifest_sha256",
        "ids",
        "logits",
        "answers",
    ):
        if reference[key] != result[key]:
            raise ValueError("Mismatch in " + key)
    if result["post_setup_kv_reads"]:
        raise ValueError("Unexpected disk reads")
    result["reference_sha256"] = digest(src)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        "parity",
        len(result["ids"]),
        len(result["answers"]),
        result["peak_bytes"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--packed-layers", type=int, default=LAYERS)
    p.add_argument("--depth", type=int, default=5)
    args = p.parse_args()
    run(args.session, args.output, args.packed_layers, args.depth)
