"""Exercise all decoder layers with repeated KV. Synthetic shapes only."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from dense_reference import CONTEXT, QUESTIONS, digest
from experiment import encode
from native import DEFAULT_MODEL, LAYERS
from packed_archive import HEAD_ROW
from packed_probe import open_archive, predict
from time_check import fingerprint


class RepeatedHeads:
    """Reread complete historical heads into disjoint slices of a single workspace."""

    def __init__(self, base, size):
        if not 0 < base.size < size or size % base.size:
            raise ValueError("Expected an integral number of complete copies")
        self.size, self.base = size, base
        self.per_scan = base.packed_bytes * (size // base.size)
        self.pairs = 0
        self.io_decode_s = 0.0

    @property
    def bytes_read(self):
        return self.base.bytes_read

    @property
    def packed_read(self):
        return self.base.packed_read

    def read_pair(self, layer, head, keys, values):
        k, v = (memoryview(buf).cast("B") for buf in (keys, values))
        if any(buf.readonly or len(buf) != self.size * HEAD_ROW for buf in (k, v)):
            raise ValueError("Expected one full writable head")
        if (layer, head) != divmod(self.pairs % (LAYERS * 2), 2):
            raise ValueError("Reader skipped or reordered a head")
        width = self.base.size * HEAD_ROW
        start = perf_counter()
        for pos in range(0, len(k), width):
            self.base.read_pair(layer, head, k[pos : pos + width], v[pos : pos + width])
        self.io_decode_s += perf_counter() - start
        self.pairs += 1


def run(a):
    if not a.extrapolate:
        raise ValueError("Acknowledge extrapolated positions")
    with ThreadPoolExecutor(max_workers=4) as pool:
        build, _, tok, info, base, _, opened = open_archive(a, pool)
        n = build["target_tokens"]
        if (
            n != 4194304
            or base.size != 8 * CONTEXT
            or build["packed_bytes"] != base.packed_bytes
        ):
            raise ValueError("Expected a 1M build of the 4M tape")
        control = json.loads(a.control.read_bytes())
        if control["layers_verified"] != LAYERS or not any(
            p["tokens"] == base.size and p["build_sha256"] == digest(a.build)
            for p in control["prefixes"]
        ):
            raise ValueError("Missing 1M audit")
        archive = RepeatedHeads(base, n)
        prompt = encode(tok, QUESTIONS[0])
        print("Verified source files", base.size, "synthetic positions", n, flush=True)
        reply = predict(a.model, archive, n, prompt, a.steps, False)
        if (
            archive.pairs != 2 * LAYERS * a.steps
            or reply["packed_bytes_read"] != archive.per_scan * a.steps
            or len(reply["scores"]) != a.steps
        ):
            raise ValueError("Unexpected work per step")
        return {
            "synthetic_repeated_kv": True,
            "history_equivalence_checked": False,
            "source": info,
            "build_sha256": digest(a.build),
            "audit_sha256": digest(a.control),
            "scripts": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "reader_capacity",
                    "packed_probe",
                    "packed_archive",
                    "dense_heads",
                    "unified_head",
                    "staged_dense",
                )
            },
            "logical_positions": n,
            "copies": n // base.size,
            "unique_packed_bytes": base.packed_bytes,
            "layers": LAYERS,
            "heads_read": archive.pairs,
            "steps": a.steps,
            "prompt_tokens": len(prompt),
            "output_fingerprint": fingerprint(reply["scores"]),
            "logical_packed_bytes": reply["packed_bytes_read"],
            "decoded_bytes": reply["read_bytes"],
            "open_s": opened,
            "read_and_decode_s": archive.io_decode_s,
            "first_s": reply["first_s"],
            "seconds": reply["seconds"],
            "peak_mlx_bytes": mx.get_peak_memory(),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--extrapolate", action="store_true")
    p.add_argument("--steps", type=int, choices=(1, 2, 4), default=2)
    for name in ("build", "control", "directory", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.set_defaults(mapped=False, uncached=True, resident=False, prefetch=False)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh output")
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print("Synthetic load only", result["seconds"], flush=True)
