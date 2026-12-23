"""Predict at a known offset from a token archive before any full-stream model run."""

import argparse
import json
import platform
import random
import resource
import subprocess
import sys
import tempfile
from hashlib import sha256
from importlib.metadata import version
from itertools import chain
from pathlib import Path
from time import perf_counter as clock

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from check_seek import SEED, N, different, source, step
from cone import Tape, carry, seek
from native import DEFAULT_MODEL, LAYERS, State, load_model
from pages import STEP


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def predict(model, hidden):
    logits = model.embed_tokens.as_linear(hidden[:, -1:, :])
    if logits.dtype != mx.bfloat16:
        raise ValueError("Expected BF16 logits")
    token = mx.argmax(logits, axis=-1)
    mx.eval(logits, token)
    return int(token.item()), logits


def continuation(model, result, count):
    """Start from one block's last hidden vector and post-eviction carry."""
    hidden, full = result
    state = carry(full)
    tokens, scores = [], []
    for i in range(count):
        token, logits = predict(model, hidden)
        tokens.append(token)
        scores.append(np.asarray(logits.view(mx.uint16)).copy())
        if i + 1 < count:
            hidden, state = step(model, state, [token])
    return np.array(tokens), np.stack(scores)


def compare(model, tape, block, actual, reference, kind, count):
    errors = different(actual, reference)
    expected, scores = continuation(model, reference, count)
    rebuilt, logits = continuation(model, actual, count)
    last = tape.read(block * STEP, (block + 1) * STEP)
    control, short = continuation(model, step(model, State(), last), count)
    return {
        "tokens": (block + 1) * STEP,
        "reference": kind,
        "kv_elements": actual[1].nbytes // 2,
        "hidden_elements": actual[0].size,
        "kv_unequal": sum(errors[:-1]),
        "hidden_unequal": errors[-1],
        "greedy_checked": count,
        "logits_checked": scores.size,
        "greedy_unequal": int(np.count_nonzero(expected != rebuilt)),
        "logits_unequal": int(np.count_nonzero(scores != logits)),
        "control_greedy_unequal": int(np.count_nonzero(expected != control)),
        "control_logits_unequal": int(np.count_nonzero(scores != short)),
        "reference_first_id": int(expected[0]),
        "reference_logits_sha256": sha256(scores.astype("<u2").tobytes()).hexdigest(),
    }


def checks(model, tape, final, sequential, count):
    """The cold prediction's actual state survives until the last comparison."""
    stop, total = sequential // STEP, tape.size // STEP
    state = State()
    for b, ids in enumerate(tape.read(0, sequential).reshape(-1, STEP)):
        ref = step(model, state, ids)
        state = carry(ref[1])
        if b + 1 in (stop // 4, stop // 2, stop):
            result = final if b == total - 1 else seek(model, tape, b)
            yield compare(model, tape, b, result, ref, "sequential", count)

    # Independent full-depth warm-up with a deliberately unrelated opening tail.
    for b in sorted({total // 4 - 1, total // 2 - 1, total - 1}):
        if b < stop:
            continue
        state = carry(step(model, State(), tape.read(0, STEP))[1])
        ids = tape.read((b - 2 * LAYERS) * STEP, (b + 1) * STEP)
        for row in ids.reshape(-1, STEP):
            ref = step(model, state, row)
            state = carry(ref[1])
        result = final if b == total - 1 else seek(model, tape, b)
        yield compare(model, tape, b, result, ref, "opening_plus_suffix", count)


def probe(args):
    mx.set_cache_limit(64 << 20)
    start = clock()
    model, _ = load_model(args.model)
    mx.eval(model.parameters())
    loaded = clock()
    tape = Tape(args.probe.read_bytes())
    ready = clock()
    if tape.size != args.tokens:
        raise ValueError("Unexpected reopened archive length")
    total = tape.size // STEP
    final = seek(model, tape, total - 1)
    sought = clock()
    token, _ = predict(model, final[0])
    # The launching process timestamps receipt. All validation comes later.
    print(token, flush=True)

    first = {
        "model_load_s": loaded - start,
        "archive_open_s": ready - loaded,
        "seek_s": sought - ready,
        "peak_rss_bytes": peak_rss(),
        "peak_mlx_bytes": mx.get_peak_memory(),
    }
    samples = []
    blocks = random.Random(SEED).sample(range(LAYERS + 1, total), args.sample)
    for b in blocks:
        start = clock()
        result = seek(model, tape, b)
        samples.append({"block": b, "seconds": clock() - start})
        del result
    times = [x["seconds"] for x in samples]
    rows = list(checks(model, tape, final, args.sequential, args.steps))
    print(
        json.dumps(
            {
                "first": first,
                "warm_seeks": samples,
                "median_seek_s": float(np.median(times)),
                "p95_seek_s": float(np.percentile(times, 95)),
                "checks": rows,
                "logical_kv_bytes": final[1].nbytes,
                "validation_peak_rss_bytes": peak_rss(),
                "validation_peak_mlx_bytes": mx.get_peak_memory(),
            }
        )
    )


def verify(tape, chunks):
    expected = np.fromiter(chain.from_iterable(chunks), dtype="<u4")
    if not np.array_equal(tape.read(0, tape.size), expected):
        raise ValueError("Reopened token archive differs from regenerated input")
    return sha256(expected.tobytes()).hexdigest()


def run(args, path):
    start = clock()
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tape = Tape.build(source(tok, "python", args.tokens))
    if tape.size != args.tokens:
        raise ValueError("Wrong input length")
    path.write_bytes(tape.data)
    packed = clock()
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--model",
        str(args.model),
        "--probe",
        str(path),
        "--tokens",
        str(args.tokens),
        "--sample",
        str(args.sample),
        "--steps",
        str(args.steps),
        "--sequential",
        str(args.sequential),
    ]
    usage = path.with_suffix(".time")
    if sys.platform == "darwin":
        cmd = ["/usr/bin/time", "-lo", str(usage), *cmd]
    launch = clock()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as child:
        line = child.stdout.readline()
        received = clock()
        if line:
            print(
                f"First ID {line.strip()} after {received - launch:.3f}s from launch",
                flush=True,
            )
        output = child.stdout.read()
        if child.wait() != 0:
            raise RuntimeError("Direct-seek worker failed")
    result = json.loads(output)
    if usage.exists():
        for stat in usage.read_text().splitlines():
            if stat.endswith("peak memory footprint"):
                result["worker_peak_footprint_bytes"] = int(stat.split()[0])
    first = result["first"]
    first.update(
        id=int(line), launch_s=received - launch, build_and_launch_s=received - start
    )
    digest = verify(Tape(path.read_bytes()), source(tok, "python", args.tokens))
    rows = result["checks"]
    result.update(
        passed=rows[-1]["reference_first_id"] == first["id"]
        and all(
            row[f"{k}_unequal"] == 0
            for row in rows
            for k in ("kv", "hidden", "greedy", "logits")
        ),
        tokens=tape.size,
        ids_checked=tape.size,
        input_sha256=digest,
        source="python",
        tape_bytes=len(tape.data),
        tape_sha256=sha256(tape.data).hexdigest(),
        build_s=packed - start,
        parent_peak_rss_bytes=peak_rss(),
        sequential_tokens=args.sequential,
        suffix_blocks=2 * LAYERS + 1,
        max_seek_input_positions=(LAYERS + 2) * STEP,
        seed=SEED,
        python=platform.python_version(),
        mlx=mx.__version__,
        transformers=version("transformers"),
        model=args.model.name,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tokens", type=int, default=N)
    p.add_argument("--sequential", type=int, default=8192)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--sample", type=int, default=12)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--probe", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    args.model = args.model.expanduser()
    if (
        not 8192 <= args.sequential <= args.tokens <= N
        or args.sequential % STEP
        or args.tokens % STEP
    ):
        p.error("Choose multiples of 64 with 8192 <= sequential <= tokens <= 4194304")
    if (
        not 1 <= args.steps <= STEP
        or not 1 <= args.sample <= args.tokens // STEP - LAYERS - 1
    ):
        p.error("Use 1–64 steps and a positive sample within the available blocks")
    if args.probe:
        probe(args)
    else:
        if args.out.exists() or not args.out.parent.is_dir():
            p.error("Choose an unused output path in an existing directory")
        with tempfile.TemporaryDirectory() as temp:
            report = run(args, Path(temp) / "tokens")
        with args.out.open("x") as out:
            json.dump(report, out, indent=2)
            out.write("\n")
        print("Passed:", report["passed"], "Median warm seek:", report["median_seek_s"])
        if not report["passed"]:
            sys.exit(1)
