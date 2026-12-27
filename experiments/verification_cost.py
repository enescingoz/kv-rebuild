"""Time verification of known continuations, never generation.

Supply the correct causal path to isolate the cost paid even if no
draft were rejected. Measure the same inputs with both GPU tile sizes.
This deliberately opens reference answers first and cannot be used as a
generator. The ordinary priority trial opens answers after generation.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

from cone import Tape
from decode_reference import RUNS, TOKENS
from dense_reference import digest
from experiment import encode
from footprint import peak_bytes
from kv_benchmark import SPEED
from native import DEFAULT_MODEL
from prompt_archive import PromptArchive
from segment_verify import SegmentReader


def cost(directory):
    source = RUNS / f"dynamic/reference-{TOKENS}.json"
    reference = json.loads(source.read_bytes())
    mx.set_cache_limit(8 << 20)
    begin = perf_counter()
    tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
    prompt = encode(tok, SPEED)
    tape = Tape((directory / "history.qbc").read_bytes())
    rows = []
    with ThreadPoolExecutor(4) as pool:
        archive = PromptArchive(directory, TOKENS, pool)
        if (
            archive.identity != reference["identity"]
            or archive.manifest_sha256 != reference["manifest_sha256"]
            or archive.build_sha256 != reference["build_sha256"]
        ):
            raise ValueError("Unexpected history")
        reader = SegmentReader(
            archive, pool, tape.read(0, TOKENS), large=True, rank_rows=32768
        )
        first, cache, bank, _ = reader._prepare(prompt)
        del bank
        if not archive.checks.sealed or first != reference["scores"][0]:
            raise ValueError("Prompt or archive failed verification")
        # Force lazy model loading before either configuration is timed.
        # Both read all 28 layers. Neither samples rows during verification.
        with reader._workspace(TOKENS + 512, []) as ring:
            reader.output.layers = list(reader.output.layers)
            mx.synchronize()
            setup = perf_counter() - begin
            print("prepared", round(setup, 3), peak_bytes(), flush=True)
            for width in (16, 12, 31):
                tiles = (16384, 65536) if width != 12 else (65536, 16384)
                path = [
                    (i - 1, [s["token"]])
                    for i, s in enumerate(reference["scores"][:width])
                ]
                for size in (*tiles, *reversed(tiles)):
                    ring.set_tile_rows(size)
                    before = archive.packed_read
                    previous = ring.wait_s
                    start = perf_counter()
                    ring.prime(archive, TOKENS)
                    scores, updated, chosen = ring.verify(reader.output, cache, path)
                    mx.synchronize()
                    seconds = perf_counter() - start
                    read = archive.packed_read - before
                    if (
                        chosen != width - 1
                        or scores != reference["scores"][1 : width + 1]
                        or read != archive.packed_bytes
                        or any(
                            c.offset != TOKENS + len(prompt) + width for c in updated
                        )
                    ):
                        raise ValueError("Incorrect path, score, offset or read volume")
                    del updated
                    rows.append(
                        {
                            "known_inputs": width,
                            "tile_rows": size,
                            "seconds": seconds,
                            "wait_s": ring.wait_s - previous,
                            "packed_read": read,
                            "scores_sha256": sha256(
                                json.dumps(scores, sort_keys=True).encode()
                            ).hexdigest(),
                        }
                    )
                    print(width, size, round(seconds, 3), flush=True)
    return {
        "method": "verification_only_known_inputs",
        "reference_sha256": digest(source),
        "tokens": TOKENS,
        "setup_s": setup,
        "process_peak_bytes": peak_bytes(),
        "measurements": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report path")
    report = cost(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
