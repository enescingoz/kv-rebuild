"""Independent source retrieval and raw Qwen answer checks on synthetic constants."""

import argparse
import json
import random
from pathlib import Path

import mlx.core as mx

from compact_reader import Reader, tokenizer
from compact_trial import LENGTHS
from cone import Tape
from dense_reference import prepare
from experiment import encode
from kv_benchmark import COLORS, FIRST


def dataset(n):
    tok = tokenizer()
    _, ids = prepare(tok, n)
    rng = random.Random(716 + int(n))
    names = [f"ROUTE_{i}" for i in rng.sample(range(10000, 100000), 24)]
    questions = []
    inserts = []
    for i, color in enumerate(rng.sample(COLORS, 12)):
        key = names[i]
        line = f'{key} = "{color}"'
        inserts.append(line)
        if i >= 6:
            key = names[i + 6]
            alias = f"{key} = {names[i]}"
            inserts.append(alias)
            expected = [line, alias]
        else:
            expected = [line]
        questions.append(("alias" if i >= 6 else "direct", key, expected, color))
    for key in names[18:]:
        questions.append(("absent", key, [], "unknown"))
    # Separate alias definitions from their targets by roughly half an archive.
    lines = inserts[:6] + inserts[6::2] + inserts[7::2]
    for j, line in enumerate(lines):
        pos = (2 * j + 1) * n // (2 * len(lines))
        snippet = encode(tok, f"\n# module_{j}.py\n{line}\n")
        ids[pos : pos + len(snippet)] = snippet
    return ids, questions


def run(n):
    ids, questions = dataset(n)
    reader = Reader(Tape.build([ids]))
    results = []
    for kind, key, expected, label in questions:
        q = f'\n# What is the string value of {key}? Use unknown if missing.\n# The value of {key} is "'
        lines = reader.bindings.lookup(q)
        tokens, _ = reader.query(encode(reader.tok, q), 4)
        value, closed, _ = reader.tok.decode(tokens).partition('"')
        results.append(
            {
                "kind": kind,
                "key": key,
                "lines_match": lines == expected,
                "expected": label,
                "answer": value if closed else None,
            }
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through", type=int, choices=LENGTHS, default=FIRST)
    p.add_argument("--output", type=Path, default=Path("results/compact"))
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    mx.set_cache_limit(32 << 20)
    for size in LENGTHS:
        rows = run(size)
        (args.output / f"symbols-{size}.json").write_text(
            json.dumps(rows, indent=2) + "\n"
        )
        print(
            size,
            sum(r["lines_match"] for r in rows),
            sum(r["expected"] == r["answer"] for r in rows[:12]),
            sum(r["expected"] == r["answer"] for r in rows[12:]),
            flush=True,
        )
        if not all(r["lines_match"] for r in rows):
            raise SystemExit("Source retrieval failed")
        if size == args.through:
            break
