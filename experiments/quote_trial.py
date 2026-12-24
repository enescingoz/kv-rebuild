"""Measure agreement-only copying from a single 4M archive and the 262K cue test."""

import argparse
import json
import random
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from check_seek import N, save_progress
from dense_reference import digest
from passage_use import POSITIONS, PREFIX, WIDTH
from quote_scan import Tape, scan

SEED = 43159
WIDTHS = (4, 8, 16, 32)
SAMPLES = 1024
LIMIT = 32


def benchmark(tape, ids, positions, widths, stop):
    cases = [(p, w) for w in widths for p in positions]
    cues = [ids[p - w : p] for p, w in cases]
    t = perf_counter()
    results = scan(tape, cues, LIMIT, start=0, stop=stop)
    seconds = perf_counter() - t
    counts = {
        str(w): {"unique": 0, "one": 0, "eight": 0, "all": 0, "ids": 0} for w in widths
    }
    for (p, w), hit in zip(cases, results, strict=True):
        n = len(hit.continuation)
        if (
            hit.occurrences < 1
            or hit.first is None
            or ids[hit.first : hit.first + w].tolist() != ids[p - w : p].tolist()
        ):
            raise ValueError("Missing original cue")
        if n > LIMIT or hit.continuation != tuple(ids[p : p + n]):
            raise ValueError("Incorrect continuation")
        row = counts[str(w)]
        row["unique"] += hit.occurrences == 1
        row["one"] += n >= 1
        row["eight"] += n >= 8
        row["all"] += n == LIMIT
        row["ids"] += n
    return {
        "scope_tokens": stop,
        "examples": len(positions),
        "seconds": seconds,
        "counts": counts,
    }


def run(a):
    info = json.loads(a.control.read_bytes())["identity"]
    tape = Tape(a.tape.read_bytes())
    ids = tape.read(0, N)
    if (
        tape.size != N
        or sha256(tape.data).hexdigest() != info["tape_sha256"]
        or sha256(ids.tobytes()).hexdigest() != info["input_sha256"]
    ):
        raise ValueError("Expected the verified 4M input")
    rng = random.Random(SEED)
    span = N // SAMPLES
    offsets = [
        i * span + rng.randint(max(WIDTHS), span - LIMIT) for i in range(SAMPLES)
    ]
    return {
        "control_sha256": digest(a.control),
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("quote_scan", "quote_trial", "passage_use")
        },
        "seed": SEED,
        "limit": LIMIT,
        "sampled": benchmark(tape, ids, offsets, WIDTHS, N),
        "rare": benchmark(tape, ids, POSITIONS, (WIDTH,), PREFIX),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("control", "tape", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Use a new output file")
    report = run(a)
    save_progress(a.out, report)
    print(report["sampled"], report["rare"])
