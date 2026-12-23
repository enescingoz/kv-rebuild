"""Compare two ways to reconstruct one historical 64-token block in the local model.
Replay the first block and last 29 complete blocks.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from check_seek import (
    LAYERS,
    STEP,
    N,
    State,
    build_and_check,
    carry,
    different,
    load_model,
    seek,
    step,
)


def replay(model, tape, b):
    assert b > LAYERS
    state = carry(step(model, State(), tape.read(0, STEP))[1])
    chunk = tape.read((b - LAYERS) * STEP, (b + 1) * STEP).reshape(-1, STEP)
    for ids in chunk[:-1]:
        state = carry(step(model, state, ids)[1])
    return step(model, state, chunk[-1])


def run():
    ref = json.loads(
        (Path(__file__).resolve().parents[1] / "runs" / "continuous.json").read_text()
    )
    mx.set_cache_limit(64 << 20)
    model, tok = load_model()
    tape, storage = build_and_check(tok, "python", N)
    assert storage == next(s for s in ref["storage"] if s["source"] == "python")
    print(storage, flush=True)
    blocks = [row["block"] for row in ref["checks"]]
    indices = [blocks[i] for i in np.linspace(0, len(blocks) - 1, 12, dtype=int)]
    algos = {"partial_layers": seek, "all_layers": replay}
    results = []
    for i, b in enumerate([blocks[1]] + indices, -1):
        r = {"block": b}
        pair = []
        for name in list(algos)[:: (1 if i % 2 == 0 else -1)]:
            t = time.monotonic()
            pair.append(algos[name](model, tape, b))
            r[name] = time.monotonic() - t
        err = different(*pair)
        r.update(kv_elements_unequal=sum(err[:-1]), hidden_elements_unequal=err[-1])
        print(i, r, flush=True)
        if i >= 0:
            results.append(r)
    medians = {k: statistics.median(x[k] for x in results) for k in algos}
    print(medians)
    return {"storage": storage, "medians": medians, "samples": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    result = run()
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
