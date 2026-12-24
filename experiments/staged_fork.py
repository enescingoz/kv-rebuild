"""Verify dense suffix blocks and answer new prompts from a staged archive.

Only the stock prefix has an independent end-to-end reference. Longer checks
compare two execution orders of the same extrapolated dense computation.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

from dense_archive import DenseArchive, ForkLayer, MappedArchive, verify_scores
from dense_reference import BLOCK, CONTEXT, QUESTIONS, digest, measure, prepare
from experiment import encode
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS
from staged_dense import MAX, decoder, head


class StagedFork:
    """Reuse the full prefix with just the embedding and current layer resident."""

    def __init__(self, path, output, archive, length):
        if not 0 < length < archive.size:
            raise ValueError("Invalid prefix")
        self.path = path
        self.output = output
        self.archive = archive
        self.layers = [ForkLayer(archive, i, length) for i in range(LAYERS)]

    def step(self, ids):
        if not len(ids) or self.layers[0].offset + len(ids) > self.archive.size:
            raise ValueError("Invalid suffix length")
        h = self.output.embed_tokens(mx.array(ids, dtype=mx.int32)[None])
        mask = "causal" if len(ids) > 1 else None
        for i, c in enumerate(self.layers):
            block = decoder(self.path, i)
            h = block(h, mask=mask, cache=c)
            mx.eval(h, c.tail)
            del block
        return measure(self.output, self.output.norm(h))


def run(args):
    mx.set_cache_limit(12 << 20)
    reference = json.loads(args.native.read_bytes())
    build = json.loads(args.build.read_bytes())
    info = build["identity"]
    if (
        digest(args.native) != build["reference_sha256"]
        or digest(args.model / "model.safetensors") != info["weights_sha256"]
        or digest(args.model / "config.json") != info["config_sha256"]
    ):
        raise ValueError("Reference or model mismatch")
    if not CONTEXT <= info["tokens"] <= MAX or info["tokens"] % CONTEXT:
        raise ValueError("Unexpected staged archive length")
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    output = head(args.model)
    started = perf_counter()
    store = MappedArchive if args.mapped else DenseArchive
    archive = store(args.directory, info, max_tokens=MAX)
    opening = perf_counter() - started
    tests = []
    # Each arbitrary follow-up uses just the disk cache and the new prompt.
    # The original input has not been regenerated yet.
    for end in sorted({CONTEXT, archive.size}):
        for j, q in enumerate(QUESTIONS):
            prefix = end - BLOCK
            before = archive.bytes_read
            start = perf_counter()
            ids = encode(tok, q)
            fork = StagedFork(args.model, output, archive, prefix)
            scores = []
            for _ in range(reference["steps"]):
                result = fork.step(ids if not scores else [scores[-1]["token"]])
                scores.append(result)
                if len(scores) == 1:
                    first = perf_counter() - start
            elapsed = perf_counter() - start
            read = archive.bytes_read - before
            if read != prefix * BYTES_PER_POSITION * len(scores):
                raise ValueError("Unexpected KV read volume")
            del fork
            row = {
                "prefix": prefix,
                "question": j,
                "first_s": first,
                "seconds": elapsed,
                "scores": scores,
                "read_bytes": read,
                "verification": None,
            }
            if end == CONTEXT:
                goal = next(
                    x
                    for x in reference["branches"]
                    if x["prefix"] == prefix and x["question"] == j
                )
                row["verification"] = verify_scores(scores, goal["scores"])
            tests.append(row)
            print("query", prefix, j, round(first, 3), round(elapsed, 3), flush=True)

    tape, ids = prepare(tok, archive.size)
    if sha256(tape.data).hexdigest() != info["tape_sha256"]:
        raise ValueError("Original tape changed")
    checks = []
    for end in range(CONTEXT, archive.size + 1, CONTEXT):
        prefix = end - BLOCK
        before = archive.bytes_read
        start = perf_counter()
        fork = StagedFork(args.model, output, archive, prefix)
        result = fork.step(ids[prefix:end])
        elapsed = perf_counter() - start
        del fork
        match = result == build["suffix_blocks"][str(end)]
        checks.append(
            {
                "end": end,
                "seconds": elapsed,
                "read_bytes": archive.bytes_read - before,
                "exact": match,
                "actual": result,
            }
        )
        print("suffix", end, match, round(elapsed, 2), flush=True)
    return {
        "identity": info,
        "build_sha256": digest(args.build),
        "native_sha256": digest(args.native),
        "queries": tests,
        "open_s": opening,
        "checks": checks,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "matched_stock_queries": all(
            r["verification"]["first_mismatch"] is None
            for r in tests
            if r["verification"]
        ),
        "matched_suffixes": all(r["exact"] for r in checks),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("build", "native", "directory", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--mapped",
        action="store_true",
        help="Read KV slices directly from mapped files",
    )
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Use a fresh report path")
    report = run(args)
    if args.mapped:
        report["mapped"] = True
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    if not (report["matched_stock_queries"] and report["matched_suffixes"]):
        raise SystemExit("Divergence")


if __name__ == "__main__":
    main()
