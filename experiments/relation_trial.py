"""Compare word lookup and masked relations on one shared, time-varying 4M archive."""

import argparse
import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

from chain_search import seek
from chain_trial import BLIND, CASES, FRESH, SIZE, TESTS, evaluate, messages, stamp
from contrast_memory_eval import digest
from native import DEFAULT_MODEL
from relation_index import TOKENIZER, WEIGHTS, Relations, build, encoder
from span_reader import VOCAB, SpanReader
from span_reader import WEIGHTS as QA
from turn_archive import Timeline, pack


def run(args):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(16 << 20)
    begin = perf_counter()
    tok = Tokenizer.from_file(str(args.tokenizer))
    files = [CASES, FRESH, BLIND]
    cases = [row for path in files for row in json.loads(path.read_bytes())]
    if len(cases) != 96:
        raise ValueError("Incomplete test")
    entries, truth, n, pad = messages(tok, cases, SIZE)
    blob = pack(tok, entries)
    del entries
    aid = sha256(blob).hexdigest()
    archive = Timeline(tok, blob)
    if archive.tape.size != SIZE:
        raise ValueError("Wrong size")
    created = perf_counter()
    print(
        "timeline", len(archive.meta), len(blob), round(created - begin, 2), flush=True
    )
    encoder_model = encoder(args.encoder)
    index = build(archive, aid, encoder_model, lowercase=args.lowercase)
    relations = Relations(archive, aid, index, encoder_model)
    indexed = perf_counter()
    print("index", len(index), round(indexed - created, 2), flush=True)
    if args.save:
        with args.save.open("xb") as f:
            f.write(blob)
        with args.save.with_suffix(".rel").open("xb") as f:
            f.write(index)
    reader = SpanReader(args.reader)
    strategies = {
        "word": lambda r, q, t: seek(archive, r, q, t),
        "relation": relations.ask,
    }
    answers = {k: {} for k in strategies}
    durations = {k: [] for k in strategies}
    for i, c in enumerate(cases):
        for k in strategies:
            answers[k][i] = {}
        for v, day in TESTS.items():
            query = c["paraphrase" if v == "paraphrase" else "question"]
            when = stamp(day)
            for k in list(strategies) if i % 2 == 0 else list(reversed(strategies)):
                start = perf_counter()
                result = strategies[k](reader, query, when)
                durations[k].append(perf_counter() - start)
                answers[k][i][v] = result
        if (i + 1) % 8 == 0:
            print(i + 1, len(cases), round(perf_counter() - indexed, 2), flush=True)
    raw = json.dumps(answers, sort_keys=True, default=asdict).encode()
    frozen = sha256(raw).hexdigest()
    if args.save:
        with args.save.with_suffix(".progress.json").open("xb") as f:
            f.write(raw)
    scores = {}
    for k, values in answers.items():
        times = durations[k]
        scores[k] = {
            "development": evaluate(cases, truth, values, range(64)),
            ("repeat" if args.lowercase else "fresh"): evaluate(
                cases, truth, values, range(64, 96)
            ),
            "median_s": median(times),
            "p95_s": sorted(times)[int(0.95 * len(times))],
            "quotes_verified": sum(
                len(x.citations) for group in values.values() for x in group.values()
            ),
        }
    return {
        "tokens_verified": archive.tape.size,
        "lowercase": args.lowercase,
        "noise": n,
        "padding_tokens": pad,
        "messages": len(archive.meta),
        "sizes": archive.sizes,
        "relation_bytes": len(index),
        "total_bytes": len(blob) + len(index),
        "indexed_names": len(relations.items),
        "archive_sha256": aid,
        "relation_sha256": sha256(index).hexdigest(),
        "decisions_sha256": frozen,
        "scores": scores,
        "build_s": created - begin,
        "index_s": indexed - created,
        "seconds": perf_counter() - begin,
        "fixtures": {p.name: digest(p) for p in files},
        "tokenizer": digest(args.tokenizer),
        "encoder": WEIGHTS,
        "bge_tokenizer": TOKENIZER,
        "reader": QA,
        "vocab": VOCAB,
        "code": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "chain_search",
                "chain_trial",
                "relation_index",
                "relation_trial",
                "semantic",
                "turn_archive",
                "current_link",
                "bridge_reader",
                "span_reader",
                "contrast_memory",
                "cone",
            )
        },
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reader", "encoder", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_MODEL / "tokenizer.json")
    p.add_argument("--save", type=Path)
    p.add_argument("--lowercase", action="store_true")
    args = p.parse_args()
    paths = [args.out]
    if args.save:
        paths.extend(
            [
                args.save,
                args.save.with_suffix(".rel"),
                args.save.with_suffix(".progress.json"),
            ]
        )
    if len({x.resolve() for x in paths}) != len(paths) or any(
        x.exists() for x in paths
    ):
        p.error("Use new, distinct paths")
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
