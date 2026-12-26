"""Scale the archived history while keeping the model input budget fixed."""

import argparse
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache

from compact_reader import WEIGHTS, Reader, generate, load, tokenizer
from cone import Tape
from dense_reference import digest, prepare
from experiment import encode
from footprint import peak_bytes
from kv_benchmark import FIRST, LAST, SPEED, facts, fixture, questions, record

LENGTHS = (FIRST, LAST, 262144, 524288, 1048576, 2097152)
PROMPTS = (
    SPEED,
    "\n# Compute a moving average.\ndef moving_average(values, width):\n    ",
    "\n# Merge two sorted sequences.\ndef merge(left, right):\n    ",
)


def corpus(tok, n):
    if n in (FIRST, LAST):
        return fixture(tok, n)
    _, ids = prepare(tok, n)
    cases = []
    for j, row in enumerate(facts()):
        pos = (2 * j + 1) * n // 64
        line = encode(tok, record(row))
        ids[pos : pos + len(line)] = line
        for kind, text in questions(row["job"]).items():
            answer = encode(tok, " " + row["city" if kind == "city" else "color"])
            if len(answer) != 1:
                raise ValueError("Need one-token label")
            cases.append((kind, encode(tok, text), answer[0]))
    return ids, cases


def full(n):
    if n not in (FIRST, LAST):
        raise ValueError("Stock context exceeded")
    net = load(WEIGHTS)
    tok = tokenizer()
    ids, cases = fixture(tok, n)
    cache = [KVCache() for _ in net.layers]
    start = perf_counter()
    for i in range(0, n, 512):
        mx.eval(net(mx.array(ids[i : i + 512])[None], cache=cache))
    build_s = perf_counter() - start
    start = perf_counter()
    ids_out, times = generate(net, cache, encode(tok, SPEED), 256, False)
    answers = []
    for _, q, _ in cases:
        for c in cache:
            c.trim(c.offset - n)
        answers.append(generate(net, cache, q, 1)[0][0])
    return {
        "n": n,
        "ids": ids_out,
        "first": times[0] - start,
        "total": times[-1] - start,
        "answers": answers,
        "build_s": build_s,
        "peak": peak_bytes(),
    }


def compact(n):
    tok = tokenizer()
    ids, cases = corpus(tok, n)
    t = perf_counter()
    tape = Tape.build([ids])
    ingest = perf_counter() - t
    t = perf_counter()
    reader = Reader(tape)
    opened = perf_counter() - t
    if not np.array_equal(ids, reader.ids):
        raise ValueError("Tape mismatch")
    trials = []
    for prompt in PROMPTS:
        out, metrics = reader.query(encode(tok, prompt), 256, stop=False)
        metrics.update(
            ids=out,
            tps=255 / (metrics["total"] - metrics["first"]),
            eos=out.index(151643) + 1 if 151643 in out else None,
        )
        trials.append(metrics)
    scores = []
    for kind, q, target in cases:
        out, m = reader.query(q, 1)
        scores.append(
            {
                "kind": kind,
                "token": out[0],
                "target": target,
                "seconds": m["first"],
                "evidence": m["evidence"],
            }
        )
    return {
        "n": n,
        "archive_bytes": len(tape.data),
        "input_sha256": sha256(ids.tobytes()).hexdigest(),
        "weights_sha256": digest(WEIGHTS),
        "weights_bytes": WEIGHTS.stat().st_size,
        "ids_verified": len(ids),
        "pack_s": ingest,
        "open_s": opened,
        "peak": peak_bytes(),
        "decode": trials,
        "answers": scores,
    }


def checks(report):
    n = report["n"]
    speeds = report["decode"]
    answers = report["answers"]
    return {
        "archive": n == report["ids_verified"],
        "lookup": len(answers) == (48 if n == FIRST else 96)
        and all(a["token"] == a["target"] for a in answers),
        "speed": len(speeds) == 3
        and all(
            len(a["ids"]) == 256 and a["tps"] >= 10 and a["first"] < 2 for a in speeds
        ),
        "ram": report["peak"] < 5_000_000_000,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/compact"))
    parser.add_argument("--through", type=int, choices=LENGTHS, default=FIRST)
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--worker", choices=["stock", "compact"])
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.worker:
        mx.set_cache_limit(32 << 20)
        n = args.through
        report = full(n) if args.worker == "stock" else compact(n)
        path = args.output / f"{args.worker}-{n}.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return
    if not WEIGHTS.exists():
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("compact_reader.py")),
                "prepare",
            ],
            check=True,
        )
    for n in LENGTHS:
        for mode in ["stock", "compact"] if args.stock and n <= LAST else ["compact"]:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--output",
                    str(args.output),
                    "--through",
                    str(n),
                    "--worker",
                    mode,
                ],
                check=True,
            )
        report = json.loads((args.output / f"compact-{n}.json").read_bytes())
        status = checks(report)
        print(
            n,
            status,
            median(a["tps"] for a in report["decode"]),
            report["peak"],
            sum(a["token"] == a["target"] for a in report["answers"]),
            flush=True,
        )
        if not all(status.values()):
            raise SystemExit("Review before scaling")
        if n == args.through:
            break


if __name__ == "__main__":
    main()
