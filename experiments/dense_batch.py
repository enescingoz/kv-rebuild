"""Amortize exact KV reads across branches of the same dense prefix.

All branches run independently, preserving their input shapes and masks.
Only the disk read and model weights are shared at each layer and step.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

from dense_archive import DenseArchive, ForkLayer, verify_scores
from dense_heads import split_step
from dense_reference import CONTEXT, QUESTIONS, digest, measure
from experiment import encode
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS, load_model
from packed_archive import PackedArchive, ParallelArchive
from staged_dense import MAX, decoder, head
from unified_head import UnifiedHead


class LayerView:
    """A single read-only layer. Each request can see only its own prefix."""

    def __init__(self, archive, end):
        if not 0 < end <= archive.size:
            raise ValueError("Invalid shared prefix")
        self.archive = archive
        self.end = end
        self.layer = None
        self.active = None

    def select(self, layer):
        self.clear()
        self.active = self.archive.load(layer, self.end)
        self.layer = layer

    def clear(self):
        self.layer = None
        self.active = None

    def load(self, layer, prefix):
        if self.active is None or layer != self.layer or not 0 < prefix <= self.end:
            raise ValueError("Invalid view")
        return tuple(z[:, :, :prefix, :] for z in self.active)


def step(path, output, slab, caches, inputs):
    hidden = [output.embed_tokens(mx.array(x, dtype=mx.int32)[None]) for x in inputs]
    for i in range(LAYERS):
        block = decoder(path, i)
        slab.select(i)
        for j, (c, seq) in enumerate(zip(caches, inputs, strict=True)):
            mask = "causal" if len(seq) > 1 else None
            hidden[j] = block(hidden[j], mask=mask, cache=c[i])
            mx.eval(hidden[j], c[i].tail)
        slab.clear()
        del block
    return [measure(output, output.norm(h)) for h in hidden]


def batch(
    path,
    tok,
    output,
    archive,
    queries,
    steps,
    *,
    split=False,
    direct=False,
    resident=False,
):
    if not queries or steps < 1:
        raise ValueError("Empty batch")
    start = perf_counter()
    inputs = [encode(tok, QUESTIONS[q]) for _, q in queries]
    if any(
        p < 1 or p + len(x) + steps - 1 > archive.size
        for (p, _), x in zip(queries, inputs, strict=True)
    ):
        raise ValueError("Out of range prompt")
    maximum = max(p for p, _ in queries)
    slab = LayerView(archive, maximum)
    caches = [[ForkLayer(slab, i, p) for i in range(LAYERS)] for p, _ in queries]
    outputs = [[] for _ in inputs]
    rounds = []
    before = archive.bytes_read
    if (direct or resident) and not split:
        raise ValueError("Choose split heads for direct reads or resident weights")
    advance = split_step if split else step
    options = {}
    if direct:
        capacity = max(
            p + len(x) + steps - 1 for (p, _), x in zip(queries, inputs, strict=True)
        )
        options["scratch"] = UnifiedHead(capacity)
    if resident:
        options["layers"] = output.layers
    for _ in range(steps):
        values = advance(path, output, slab, caches, inputs, **options)
        for rows, new in zip(outputs, values, strict=True):
            rows.append(new)
        rounds.append(perf_counter() - start)
        inputs = [[x["token"]] for x in values]
        print(len(rounds), len(inputs), round(rounds[-1], 2), flush=True)
    actual = archive.bytes_read - before
    if actual != maximum * BYTES_PER_POSITION * steps:
        raise ValueError("Unexpected read volume")
    return {
        "first_s": rounds[0],
        "rounds_s": rounds,
        "seconds": rounds[-1],
        "read_bytes": actual,
        "individual_read_bytes": sum(p for p, _ in queries)
        * BYTES_PER_POSITION
        * steps,
        "branches": [
            {"prefix": p, "question": q, "scores": out}
            for (p, q), out in zip(queries, outputs, strict=True)
        ],
    }


def run(a, pool=None):
    mx.set_cache_limit(12 << 20)
    reference = json.loads(a.reference.read_bytes())
    # A staged fork already includes the reference scores at extrapolated offsets.
    expected = reference["queries"] if "queries" in reference else reference["branches"]
    queries = [(r["prefix"], r["question"]) for r in expected]
    steps = len(expected[0]["scores"])
    info = reference["identity"]
    if (
        digest(a.model / "model.safetensors") != info["weights_sha256"]
        or digest(a.model / "config.json") != info["config_sha256"]
    ):
        raise ValueError("Wrong model")
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    if a.resident and info["tokens"] > MAX:
        raise ValueError("Stage the model at long lengths")
    output = load_model(a.model)[0] if a.resident else head(a.model)
    options = {"split": a.split_heads, "direct": a.direct, "resident": a.resident}
    start = perf_counter()
    if pool is not None:
        archive = ParallelArchive(a.directory, info, pool)
    elif a.packed:
        archive = PackedArchive(a.directory, info)
    else:
        archive = DenseArchive(a.directory, info, max_tokens=MAX)
    opened = perf_counter() - start
    if a.serial:
        results = [
            batch(a.model, tok, output, archive, [q], steps, **options) for q in queries
        ]
        data = {
            "serial": True,
            "seconds": sum(r["seconds"] for r in results),
            "first_s": results[0]["first_s"],
            "read_bytes": archive.bytes_read,
            "individual_read_bytes": sum(r["individual_read_bytes"] for r in results),
            "branches": [
                {**r["branches"][0], "first_s": r["first_s"], "seconds": r["seconds"]}
                for r in results
            ],
        }
    else:
        data = batch(a.model, tok, output, archive, queries, steps, **options)
    if a.split_heads:
        data["split_heads"] = True
    data.update(direct=a.direct, resident=a.resident)
    if a.packed:
        data.update(
            packed_bytes_read=archive.packed_read, packed_bytes=archive.packed_bytes
        )
    for actual, target in zip(data["branches"], expected, strict=True):
        actual["verification"] = verify_scores(actual["scores"], target["scores"])
    data.update(
        reference_sha256=digest(a.reference),
        identity=info,
        process_scope="extrapolated" if info["tokens"] > CONTEXT else "native",
        peak_mlx_bytes=mx.get_peak_memory(),
        open_s=opened,
        passed=all(
            r["verification"]["first_mismatch"] is None for r in data["branches"]
        ),
    )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "reference", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument(
        "--serial",
        action="store_true",
        help="Run each branch separately as a latency control",
    )
    p.add_argument(
        "--split-heads",
        action="store_true",
        help="Read just one KV head per layer at a time",
    )
    p.add_argument(
        "--direct", action="store_true", help="Read KV into reusable MLX storage"
    )
    p.add_argument(
        "--resident", action="store_true", help="Retain decoder weights between steps"
    )
    p.add_argument(
        "--packed", action="store_true", help="Decode a losslessly packed archive"
    )
    p.add_argument(
        "--parallel", action="store_true", help="Overlap decoding the K and V files"
    )
    a = p.parse_args()
    if a.parallel and not a.packed:
        p.error("Parallel decoding needs packed files")
    if a.packed and not a.direct:
        p.error("Packed archives require --direct and --split-heads")
    if (a.direct or a.resident) and not a.split_heads:
        p.error("Direct and resident modes require --split-heads")
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Use a fresh report file")
    if a.parallel:
        with ThreadPoolExecutor(1) as pool:
            result = run(a, pool)
        result["parallel"] = True
    else:
        result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    if not result["passed"]:
        raise SystemExit("Mismatch")


if __name__ == "__main__":
    main()
