"""Compare rereading a match with reconstructing its local KV using the same search and grader."""

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

import mlx.core as mx
import numpy as np

import native
import readback as r


def fresh(model, tape, start, stop):
    ids = np.concatenate([tape.read(0, native.SINK), tape.read(start, stop)])
    _, state = native.forward(model, native.State(), ids)
    mx.eval(state.kv)
    return state


def run():
    saved = json.loads(
        (Path(__file__).resolve().parents[1] / "runs" / "readback.json").read_text()
    )
    mx.set_cache_limit(64 << 20)
    model, tok = r.load_model()
    tape = r.make_tape(tok, r.N)
    digest = hashlib.sha256(tape.data).hexdigest()
    print("sealed tape", len(tape.data), digest, flush=True)
    assert digest == saved["checksum"]
    chosen = random.Random(int(digest, 16)).sample(range(r.N // 1024), 32)
    jobs = [
        (key, kind, value)
        for i, (_, _, key, kind, value) in enumerate(r.questions(tok, r.SEED, r.N))
        if i in chosen
    ]
    assert [(p["key"], p["kind"], p["expected"]) for p in saved["predictions"]] == jobs
    methods = {"rebuild": r.window, "fresh": fresh}
    run = {"checksum": digest, "samples": []}
    for i, (key, kind, value) in enumerate(jobs):
        trial = {}
        for name in list(methods)[:: (1 if i % 2 == 0 else -1)]:
            row = r.ask(model, tok, tape, key, kind, build_window=methods[name])
            r.grade(row, value)
            trial[name] = row
        assert (
            trial["fresh"]["offset"]
            == trial["rebuild"]["offset"]
            == saved["predictions"][i]["offset"]
        )
        run["samples"].append(trial)
        print(i + 1, key, kind, *(trial[n]["correct"] for n in methods), flush=True)
    for method in methods:
        rows = [t[method] for t in run["samples"]]
        stats = {
            key: statistics.median(r[key] for r in rows)
            for key in ["total_seconds", "search_seconds", "seek_seconds"]
        }
        stats["correct"] = sum(r["correct"] for r in rows)
        run[method] = stats
        print(method, stats)
    return run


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
