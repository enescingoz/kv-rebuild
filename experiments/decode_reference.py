"""A fixed, longer greedy control using stock two-head decoder calls through 2M."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from dense_reference import digest
from experiment import encode
from footprint import peak_bytes
from kv_benchmark import SPEED
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS
from packed_probe import FullWidth, open_archive, wide_step

RUNS = Path(__file__).resolve().parents[1] / "runs"
TOKENS = 2_097_152
STEPS = 32


def open_checked(root, pool):
    build = RUNS / f"research/seg-{TOKENS}.json"
    opts = SimpleNamespace(
        directory=root,
        build=build,
        model=DEFAULT_MODEL,
        extrapolate=True,
        resident=False,
        prefetch=False,
        mapped=False,
        uncached=True,
    )
    report, _, tok, info, archive, _, opened = open_archive(opts, pool)
    ids = encode(tok, SPEED)
    if archive.size != TOKENS or len(ids) + STEPS > 512:
        raise ValueError("Wrong history or prompt length")
    return (
        ids,
        archive,
        {
            "identity": info,
            "build_sha256": digest(build),
            "manifest_sha256": report["manifest_sha256"],
            "prompt_sha256": sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest(),
            "prompt_tokens": len(ids),
            "open_s": opened,
            "packed_bytes": archive.packed_bytes,
        },
    )


def open_prefix(root, n, pool):
    """Use a previously sealed prefix of the same immutable archive."""
    from tokenizers import Tokenizer

    from prefix_trial import CheckedPrefix

    t = perf_counter()
    archive = CheckedPrefix(root, n, pool)
    tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
    ids = encode(tok, SPEED)
    return (
        ids,
        archive,
        {
            "identity": archive.identity,
            "build_sha256": archive.build_sha256,
            "manifest_sha256": archive.manifest_sha256,
            "prompt_sha256": sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest(),
            "prompt_tokens": len(ids),
            "open_s": perf_counter() - t,
            "packed_bytes": archive.packed_bytes,
        },
    )


def record(root, out, n=TOKENS):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        ids, archive, result = (
            open_checked(root, pool) if n == TOKENS else open_prefix(root, n, pool)
        )
        print("validated", archive.size, round(result["open_s"], 2), flush=True)
        scores, times = [], []
        caches = [FullWidth(archive.size) for _ in range(LAYERS)]
        start = perf_counter()
        for i in range(STEPS):
            score = wide_step(DEFAULT_MODEL, archive, caches, ids)
            scores.append(score)
            times.append(perf_counter() - start)
            ids = [score["token"]]
            print(i + 1, round(times[-1], 2), peak_bytes(), flush=True)
        if (
            archive.bytes_read != STEPS * n * BYTES_PER_POSITION
            or archive.packed_read != STEPS * archive.packed_bytes
        ):
            raise ValueError("Unexpected reference scan count")
        result.update(
            method="stock_two_head",
            scores=scores,
            elapsed_s=times,
            peak_bytes=peak_bytes(),
            packed_read=archive.packed_read,
            decoded_bytes=archive.bytes_read,
        )
    with out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--tokens",
        type=int,
        default=TOKENS,
        choices=[262144, 524288, 1048576, 1572864, TOKENS],
    )
    args = p.parse_args()
    record(args.directory, args.output, args.tokens)
