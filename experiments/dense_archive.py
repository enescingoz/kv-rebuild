"""Exact stock Qwen attention with a disk-backed, layer-at-a-time KV archive."""

import argparse
import json
import shutil
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache

from dense_reference import (
    BLOCK,
    CONTEXT,
    QUESTIONS,
    digest,
    identity,
    measure,
    prepare,
    probe_sizes,
    raw,
)
from experiment import encode
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS, load_model

HEADS = 2
HEAD_DIM = 128
ROW = HEADS * HEAD_DIM * 2
FORMAT = "dense-qwen2-bf16-v1"


def cache_file(root, layer, name):
    return root / f"{layer:02d}.{name}.bf16"


def prefill(model, ids, root, info, *, progress=True):
    """Preserve the reference's 512-token matmuls, masks and RoPE offsets.

    Token order and layer order can interchange because the only dependencies
    of a block are its lower layer and the earlier blocks at its current layer.
    """
    if len(ids) != info["tokens"] or not 0 < len(ids) <= CONTEXT:
        raise ValueError("Invalid length for native Qwen")
    if root.exists():
        raise FileExistsError(root)
    if (
        shutil.disk_usage(root.parent).free
        < len(ids) * BYTES_PER_POSITION + 2_000_000_000
    ):
        raise OSError("Not enough space for the dense KV files")
    root.mkdir(mode=0o700)
    chunks = [
        model.embed_tokens(mx.array(ids[j : j + BLOCK], dtype=mx.int32)[None])
        for j in range(0, len(ids), BLOCK)
    ]
    mx.eval(chunks)
    signatures = []
    for i, layer in enumerate(model.layers):
        cache = KVCache()
        for j in range(len(chunks)):
            mask = create_attention_mask(chunks[j], cache)
            chunks[j] = layer(chunks[j], mask=mask, cache=cache)
            mx.eval(chunks[j], cache.keys, cache.values)
        if cache.offset != len(ids):
            raise ValueError("Incomplete layer")
        pair = []
        for part, values in zip(("k", "v"), cache.keys_and_values(), strict=True):
            path = cache_file(root, i, part)
            raw(values).tofile(path)
            pair.append(digest(path))
        signatures.append(pair)
        del cache, values
        if progress:
            print("layer", i + 1, "peak MLX", mx.get_peak_memory(), flush=True)
    blocks = [measure(model, model.norm(x)) for x in chunks]
    metadata = {"format": FORMAT, "identity": info, "layer_sha256": signatures}
    (root / "manifest.json").write_text(json.dumps(metadata, sort_keys=True))
    return blocks, signatures


class DenseArchive:
    """Read-only archive. Opening validates the files once, outside the query timer."""

    def __init__(self, root, expected, *, max_tokens=CONTEXT):
        self.root = root
        manifest = json.loads((root / "manifest.json").read_bytes())
        if manifest["format"] != FORMAT or manifest["identity"] != expected:
            raise ValueError("Archive belongs to another input or model")
        self.size = expected["tokens"]
        signatures = manifest["layer_sha256"]
        if len(signatures) != LAYERS or not 0 < self.size <= max_tokens:
            raise ValueError("Bad archive geometry")
        for i, checks in enumerate(signatures):
            for key, signature in zip(("k", "v"), checks, strict=True):
                path = cache_file(root, i, key)
                if path.stat().st_size != self.size * ROW or digest(path) != signature:
                    raise ValueError("Invalid dense layer")
        self.bytes_read = 0

    def load(self, layer, prefix):
        if not 0 < prefix <= self.size or not 0 <= layer < LAYERS:
            raise ValueError("Invalid layer or prefix length")
        # Layout matches MLX-LM, one contiguous segment per KV head.
        result = []
        for key in ("k", "v"):
            array = np.empty((1, HEADS, prefix, HEAD_DIM), dtype="<u2")
            with cache_file(self.root, layer, key).open("rb", buffering=0) as stream:
                for h in range(HEADS):
                    stream.seek(h * self.size * HEAD_DIM * 2)
                    dst = memoryview(array[0, h]).cast("B")
                    while dst:
                        count = stream.readinto(dst)
                        if not count:
                            raise ValueError("Truncated cache")
                        self.bytes_read += count
                        dst = dst[count:]
            result.append(mx.array(array).view(mx.bfloat16))
        return tuple(result)


class MappedArchive(DenseArchive):
    """Read the same logical prefix without a second, writable NumPy buffer.

    bytes_read counts bytes referenced. The OS can fault entire pages, serve
    from cache or read ahead beyond the requested prefix.
    """

    def load(self, layer, prefix):
        if not 0 < prefix <= self.size or not 0 <= layer < LAYERS:
            raise ValueError("Invalid layer or prefix length")
        tensors = []
        for key in ("k", "v"):
            path = cache_file(self.root, layer, key)
            if path.stat().st_size != self.size * ROW:
                raise ValueError("Invalid dense layer size")
            # A single strided mmap of two truncated heads was extremely
            # slow. Expose only contiguous, read-only slices to MLX.
            heads = []
            for h in range(HEADS):
                data = np.memmap(
                    path,
                    mode="r",
                    dtype="<u2",
                    offset=h * self.size * HEAD_DIM * 2,
                    shape=(1, 1, prefix, HEAD_DIM),
                )
                part = mx.array(np.asarray(data)).view(mx.bfloat16)
                mx.eval(part)
                heads.append(part)
                del data, part
            sliced = mx.concatenate(heads, axis=1)
            mx.eval(sliced)
            self.bytes_read += sliced.nbytes
            tensors.append(sliced)
            del heads, sliced
        return tuple(tensors)


class ForkLayer:
    """Keep only new suffix KV resident across decoder calls."""

    def __init__(self, archive, layer, prefix):
        self.archive = archive
        self.layer = layer
        self.prefix = self.offset = prefix
        self.tail = None

    def update_and_fetch(self, k, v):
        base = self.archive.load(self.layer, self.prefix) if self.prefix else None
        current = (k, v)
        if self.tail is not None:
            current = tuple(
                mx.concatenate([p, x], axis=2)
                for p, x in zip(self.tail, current, strict=True)
            )
        self.tail = current
        self.offset += k.shape[2]
        if base is None:
            return current
        return tuple(
            mx.concatenate([b, x], axis=2) for b, x in zip(base, current, strict=True)
        )


class Fork:
    def __init__(self, model, archive, prefix):
        if not 0 <= prefix <= archive.size:
            raise ValueError("Invalid prefix")
        self.model = model
        self.layers = [ForkLayer(archive, i, prefix) for i in range(len(model.layers))]

    def step(self, ids):
        if not len(ids) or self.layers[0].offset + len(ids) > CONTEXT:
            raise ValueError("Empty input or out of context")
        h = self.model.embed_tokens(mx.array(ids, dtype=mx.int32)[None])
        mask = "causal" if len(ids) > 1 else None
        for layer, c in zip(self.model.layers, self.layers, strict=True):
            h = layer(h, mask=mask, cache=c)
            # Do not retain a lazy graph referencing every prefix layer.
            mx.eval(h, c.tail)
        return measure(self.model, self.model.norm(h))


def branches(model, tok, archive, steps):
    results = []
    for prefix in probe_sizes(archive.size):
        for j, q in enumerate(QUESTIONS):
            start = perf_counter()
            read = archive.bytes_read
            query = encode(tok, q)
            fork = Fork(model, archive, prefix)
            scores = []
            for _ in range(steps):
                data = query if not scores else [scores[-1]["token"]]
                scores.append(fork.step(data))
                if len(scores) == 1:
                    first = perf_counter() - start
            elapsed = perf_counter() - start
            results.append(
                {
                    "prefix": prefix,
                    "question": j,
                    "input_tokens": len(query),
                    "first_s": first,
                    "seconds": elapsed,
                    "read_bytes": archive.bytes_read - read,
                    "scores": scores,
                }
            )
            print(prefix, j, round(first, 3), round(elapsed, 3), flush=True)
    return results


def verify_scores(actual, expected):
    if len(actual) != len(expected) or not actual:
        raise ValueError("Incomplete comparison")
    return {
        "compared": len(expected),
        "matches": sum(a == b for a, b in zip(actual, expected, strict=True)),
        "first_mismatch": next(
            (
                i
                for i, (a, b) in enumerate(zip(actual, expected, strict=True))
                if a != b
            ),
            None,
        ),
    }


def run(args):
    reference = json.loads(args.reference.read_text())
    goal = reference["identity"]
    if (
        not 2 * BLOCK <= goal["tokens"] <= CONTEXT
        or goal["tokens"] % BLOCK
        or not 1 <= reference["steps"] <= 64
    ):
        raise ValueError("Invalid reference")
    mx.set_cache_limit(48 << 20)
    model, tok = load_model(args.model)
    if args.mode == "build":
        tape, ids = prepare(tok, goal["tokens"])
        if identity(args.model, tape, ids) != goal:
            raise ValueError("Reference inputs differ")
        started = perf_counter()
        blocks, pairs = prefill(model, ids, args.directory, goal)
        rows = verify_scores(blocks, reference["blocks"])
        layers = verify_scores(pairs, reference["layer_sha256"])
        report = {
            "blocks": rows,
            "layers": layers,
            "elapsed_s": perf_counter() - started,
            "passed": all(x["first_mismatch"] is None for x in (rows, layers)),
        }
    else:
        if (
            digest(args.model / "model.safetensors") != goal["weights_sha256"]
            or digest(args.model / "config.json") != goal["config_sha256"]
        ):
            raise ValueError("Wrong model")
        started = perf_counter()
        archive = DenseArchive(args.directory, goal)
        opened = perf_counter() - started
        if any(
            1 > c["prefix"] or c["prefix"] >= archive.size
            for c in reference["branches"]
        ):
            raise ValueError("Invalid fork point")
        results = branches(model, tok, archive, reference["steps"])
        for a, b in zip(results, reference["branches"], strict=True):
            if any(a[k] != b[k] for k in ("prefix", "question", "input_tokens")):
                raise ValueError("Different branch inputs")
            a["verification"] = verify_scores(a["scores"], b["scores"])
            if a["read_bytes"] != a["prefix"] * BYTES_PER_POSITION * reference["steps"]:
                raise ValueError("Unexpected I/O")
        report = {
            "branches": results,
            "open_s": opened,
            "read_bytes": archive.bytes_read,
            "passed": all(r["verification"]["first_mismatch"] is None for r in results),
        }
    report.update(
        mode=args.mode,
        reference_sha256=digest(args.reference),
        identity=goal,
        directory_bytes=sum(p.stat().st_size for p in args.directory.iterdir()),
        peak_mlx_bytes=mx.get_peak_memory(),
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("build", "fork"))
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Choose unused output path")
    report = run(args)
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    if not report["passed"]:
        raise SystemExit("Native mismatch")


if __name__ == "__main__":
    main()
