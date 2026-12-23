"""Evaluate a domain-specific reader on unmarked comments, one question at a time."""

import argparse
import json
from dataclasses import asdict
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter as clock

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from ask_history import matches
from check_seek import N
from event_memory import EventMemory, build_events
from evidence_cases import make_cases
from native import DEFAULT_MODEL
from semantic import PassageModel


def summarize(rows):
    result = {}
    for kind in sorted({r["kind"] for r in rows} | {"all"}):
        subset = [r for r in rows if kind == "all" or r["kind"] == kind]
        times = [r["seconds"] for r in subset]
        result[kind] = {
            "questions": len(subset),
            "all_evidence": sum(r["retrieved"] for r in subset),
            "correct": sum(r["correct"] for r in subset),
            "correct_with_evidence": sum(
                r["correct"] and r["retrieved"] for r in subset
            ),
            "abstentions": sum(r["reply"]["answer"] == "Unknown" for r in subset),
            "median_s": float(np.median(times)),
            "p95_s": float(np.percentile(times, 95)),
        }
    return result


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def run(args):
    begin = clock()
    tokfile = args.model / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokfile))
    tape, cases = make_cases(tok, args.tokens, split=args.split, plain=True)
    packed = clock()
    encoder = PassageModel(args.dense)
    loaded = clock()
    blob = build_events(tok, tape, encoder)
    reader = EventMemory(tok, tape, blob, encoder)
    indexed = clock()
    rows = []
    for case in cases:
        start = clock()
        reply = reader.ask(case.question)
        elapsed = clock() - start
        rows.append(
            {
                **asdict(case),
                "reply": asdict(reply),
                "correct": matches(reply.answer, case.answer),
                "retrieved": set(case.evidence).issubset(reply.evidence),
                "seconds": elapsed,
            }
        )
    return {
        "split": args.split,
        "candidate_source": "comments",
        "tokens": tape.size,
        "candidates": reader.candidates,
        "subjects_and_entities": len(reader.postings),
        "events": sum(
            len(spans) for roles in reader.postings.values() for spans in roles.values()
        ),
        "tape_sha256": sha256(tape.data).hexdigest(),
        "tape_bytes": len(tape.data),
        "index_sha256": sha256(blob).hexdigest(),
        "index_bytes": len(blob),
        "tape_plus_index_bytes": len(tape.data) + len(blob),
        "fixture_seconds": packed - begin,
        "encoder_load_s": loaded - packed,
        "index_s": indexed - loaded,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "mlx": mx.__version__,
        "code_sha256": {
            name: digest(Path(__file__).with_name(name))
            for name in (
                "event_memory.py",
                "eval_events.py",
                "evidence_cases.py",
                "semantic.py",
                "ask_history.py",
            )
        },
        "weights_and_tokenizer_sha256": {
            "tokenizer": digest(tokfile),
            "dense": digest(args.dense / "model.safetensors"),
            "dense_tokenizer": digest(args.dense / "tokenizer.json"),
        },
        "summary": summarize(rows),
        "questions": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, default=N)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--dense", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Choose a new output path in an existing directory")
    mx.set_cache_limit(64 << 20)
    result = run(args)
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(json.dumps(result["summary"], indent=2))
