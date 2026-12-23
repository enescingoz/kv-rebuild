"""A constructive forgetting test. Compare two histories tensor by tensor."""

import argparse
import json
import random
from pathlib import Path

import mlx.core as mx
import numpy as np

from cone import Tape
from experiment import Probe, blocks, encode
from native import DEFAULT_MODEL, LAYERS, load_model
from pages import STEP, PagedStream
from readback import ask
from recall import NAMES

SEED = 731804
LENGTH = 8192
POSITION = 4 * STEP + 16


def history(tok, value):
    # Change one six-digit code. Later records are identical across histories.
    first = Probe(POSITION, "Raven", value)
    rng = random.Random(SEED)
    later = [
        Probe(3072 + 160 * i, label, str(rng.randrange(10**7, 10**8)))
        for i, label in enumerate(NAMES[:28])
    ]
    ids = np.array(
        [i for b in blocks(tok, LENGTH, SEED, [first, *later]) for i in b], dtype="<u4"
    )
    return first, ids


def tensors(reader):
    out = [x.view(mx.uint16) for pair in reader.sinks.kv for x in pair]
    for page in reader.pages:
        for x in page.arrays:
            out.append(x.view(mx.uint16) if x.dtype == mx.bfloat16 else x)
    return out


def identical(xs, ys):
    checks = [mx.array_equal(x, y) for x, y in zip(xs, ys, strict=True)]
    mx.eval(checks)
    return all(c.item() for c in checks)


def run(model, tok):
    histories = [history(tok, v) for v in ("162534", "973821")]
    diff = np.flatnonzero(histories[0][1] != histories[1][1])
    if len(diff) != 6 or diff[0] // STEP != diff[-1] // STEP:
        raise AssertionError("Expected a single edit in one block")
    changed = int(diff[0]) // STEP
    streams = [PagedStream(model, tok), PagedStream(model, tok)]
    last_change = None
    stored_early = []
    for start in range(0, LENGTH, STEP):
        for stream, (_, ids) in zip(streams, histories, strict=True):
            stream.push(ids[start : start + STEP], final=start + STEP == LENGTH)
        if start // STEP == changed + 1:
            stored_early = [
                any(i <= diff[0] and i + 20 > diff[-1] for i in s.bank) for s in streams
            ]
        if changed <= start // STEP <= changed + LAYERS + 1:
            tails = [
                [v.view(mx.uint16) for pair in s.state.kv for v in pair]
                for s in streams
            ]
            if not identical(*tails):
                last_change = start // STEP
    a, b = streams
    readers = [s.seal() for s in streams]
    arrays = [tensors(r) for r in readers]
    same = len(arrays[0]) == len(arrays[1]) and identical(*arrays)
    if not all(stored_early) or not same or a.scores != b.scores:
        raise AssertionError("The two retained states are distinguishable")
    results = []
    for (r, ids), reader in zip(histories, readers, strict=True):
        reply, _ = reader.answer(model, tok, encode(tok, r.prompt()))
        found = ask(model, tok, Tape.build([ids]), r.label, "access code")
        results.append(
            {
                "expected": r.value,
                "sealed_reply": tok.decode(reply),
                "reconstructed_reply": found["decoded"],
            }
        )
    return {
        "tokens": LENGTH,
        "differing_positions": diff.tolist(),
        "edited_block": changed,
        "last_different_carry_block_observed": last_change,
        "originally_retained": stored_early,
        "identical_sealed_tensors": same,
        "sealed_arrays_compared": len(arrays[0]),
        "sealed_bytes": readers[0].nbytes,
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = p.parse_args()
    mx.set_cache_limit(64 << 20)
    print(json.dumps(run(*load_model(args.model)), indent=2))
