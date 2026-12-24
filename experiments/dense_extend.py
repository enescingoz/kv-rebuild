"""Append a suffix to an immutable dense archive, streaming one layer at a time.

The input is the same Python token sequence at a greater length. Recompute a
small overlap as a check, then write only KV for previously unseen positions.
All extended positions are explicitly outside the configured context.
"""

import argparse
import json
import shutil
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx_lm.models.cache import KVCache
from tokenizers import Tokenizer

from check_seek import save_progress
from dense_archive import FORMAT, MappedArchive, cache_file
from dense_reference import BLOCK, CONTEXT, digest, fingerprint, measure, prepare
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS
from staged_dense import MAX, decoder, embed_all, head, save_tensor
from staged_fork import StagedFork


class JoinedArchive:
    """View a read-only prefix and a new segment as one head-major archive."""

    def __init__(self, base, extra):
        self.base, self.extra = base, extra
        self.size = base.size + extra.size

    def load(self, i, prefix):
        if not 0 < prefix <= self.size:
            raise ValueError("Invalid prefix")
        if prefix <= self.base.size:
            return self.base.load(i, prefix)
        a = self.base.load(i, self.base.size)
        b = self.extra.load(i, prefix - self.base.size)
        result = tuple(
            mx.concatenate([x, y], axis=2) for x, y in zip(a, b, strict=True)
        )
        mx.eval(result)
        return result


def overlap(pair, start, end):
    return [fingerprint(x[:, :, start:end]) for x in pair]


def preload(archive, layer, add, recheck):
    """Reserve the final size and invalidate a small tail for recomputation."""
    old = archive.load(layer, archive.size)
    start = archive.size - recheck
    expected = overlap(old, start, archive.size)
    pad = mx.zeros((1, 2, add, 128), dtype=mx.bfloat16)
    cache = KVCache()
    cache.keys, cache.values = (mx.concatenate([x, pad], axis=2) for x in old)
    cache.offset = start
    mx.eval(cache.keys, cache.values)
    return cache, expected


def append_layer(path, archive, directory, i, rows, add, recheck):
    begin = perf_counter()
    model = decoder(path, i)
    cache, expected = preload(archive, i, add, recheck)
    for j in range(len(rows)):
        rows[j] = model(rows[j], mask="causal", cache=cache)
        mx.eval(rows[j], cache.keys, cache.values)
    if cache.offset != archive.size + add:
        raise RuntimeError("Unexpected final length")
    values = cache.keys_and_values()
    verified = overlap(values, archive.size - recheck, archive.size) == expected
    if not verified:
        raise ValueError(f"Cache overlap mismatch at layer {i}")
    pair = []
    for key, x in zip(("k", "v"), values, strict=True):
        check, _ = save_tensor(
            cache_file(directory, i, key), x[:, :, archive.size :, :], 0
        )
        pair.append(check)
    return {
        "overlap_exact": verified,
        "kv_sha256": pair,
        "seconds": perf_counter() - begin,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


def run(args):
    mx.set_cache_limit(8 << 20)
    base_report = json.loads(args.build.read_bytes())
    info = base_report["identity"]
    n = info["tokens"]
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    if not CONTEXT <= n <= MAX or n % CONTEXT:
        raise ValueError("Invalid base length")
    if (
        digest(args.model / "model.safetensors") != info["weights_sha256"]
        or digest(args.model / "config.json") != info["config_sha256"]
    ):
        raise ValueError("Wrong weights or config")
    added = args.add
    check = args.recheck
    if (
        shutil.disk_usage(args.directory.parent).free
        < added * BYTES_PER_POSITION + 5_000_000_000
    ):
        raise OSError("Insufficient space for dense suffix")
    tape, ids = prepare(tok, n + added)
    if sha256(ids[:n].tobytes()).hexdigest() != info["input_sha256"]:
        raise ValueError("Input does not extend the saved prefix")
    archive = MappedArchive(args.base, info, max_tokens=MAX)
    if [x["kv_sha256"] for x in base_report["layers"]] != json.loads(
        (args.base / "manifest.json").read_bytes()
    )["layer_sha256"]:
        raise ValueError("Wrong parent cache")
    args.directory.mkdir(mode=0o700)
    begin = perf_counter()
    rows = embed_all(args.model, ids[n - check :])
    results = []
    for i in range(LAYERS):
        result = append_layer(
            args.model, archive, args.directory, i, rows, added, check
        )
        results.append(result)
        print(
            i + 1,
            "layers",
            round(result["seconds"], 2),
            "seconds",
            result["peak_mlx_bytes"],
            flush=True,
        )
    output = head(args.model)
    original = measure(output, output.norm(rows[check // BLOCK - 1]))
    end = measure(output, output.norm(rows[-1]))
    reuse = original == base_report["suffix_blocks"][str(n)]
    if not reuse:
        raise ValueError("End of previous prompt changed")
    extra_info = {
        "tokens": added,
        "parent_sha256": digest(args.build),
        "input_sha256": sha256(ids[n:].tobytes()).hexdigest(),
    }
    save_progress(
        args.directory / "manifest.json",
        {
            "format": FORMAT,
            "identity": extra_info,
            "layer_sha256": [r["kv_sha256"] for r in results],
        },
    )
    elapsed = perf_counter() - begin
    # Reopen only the files to repeat the last block with a separate, token-major call.
    del output, rows, archive
    start = perf_counter()
    parent = MappedArchive(args.base, info, max_tokens=MAX)
    extra = MappedArchive(args.directory, extra_info)
    joined = JoinedArchive(parent, extra)
    branch = StagedFork(args.model, head(args.model), joined, joined.size - BLOCK)
    reopen = perf_counter() - start
    t = perf_counter()
    final = branch.step(ids[-BLOCK:])
    latency = perf_counter() - t
    return {
        "base_identity": info,
        "extended_tokens": tape.size,
        "extrapolated": True,
        "appended": extra_info,
        "checked_overlap": check,
        "extended_tape_sha256": sha256(tape.data).hexdigest(),
        "layers": results,
        "append_seconds": elapsed,
        "append_kv_bytes": added * BYTES_PER_POSITION,
        "overlap_end": original,
        "overlap_prediction_exact": reuse,
        "suffix": end,
        "reopened": final,
        "reopened_exact": end == final,
        "reopen_s": reopen,
        "suffix_s": latency,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("build", "base", "directory", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--add", type=int, default=CONTEXT)
    p.add_argument("--recheck", type=int, default=8192)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir() or a.directory.exists():
        p.error("Choose a fresh directory and output path")
    if any(not BLOCK <= v <= CONTEXT or v % BLOCK for v in (a.add, a.recheck)):
        p.error("Overlap and suffix must be positive multiples of 512 up to 131072")
    report = run(a)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    if not report["reopened_exact"]:
        raise SystemExit("Reopened block mismatch")


if __name__ == "__main__":
    main()
