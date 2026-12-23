"""Evaluate retrieval and answer accuracy separately on archived synthetic logs."""

import argparse
import json
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter as clock

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from check_seek import N
from evidence_cases import make_cases, notes
from native import DEFAULT_MODEL
from semantic import (
    PassageIndex,
    PassageModel,
    comments,
    encode_index,
    focus,
    read_passages,
)

SOURCE = Path(__file__).parent
K = 10


def answer(reader, passages, question):
    from mlx_lm import generate

    model, tok = reader
    prompt = tok.apply_chat_template(
        [
            {
                "role": "system",
                "content": (
                    "Answer using the notes in chronological order. Distinguish current from "
                    "previous assignments. Follow links between related notes. Return only the "
                    "requested name or city, without explanation. If unknown return Unknown."
                ),
            },
            {
                "role": "user",
                "content": "Notes, oldest first:\n"
                + "\n".join("- " + line for line in passages)
                + "\n\n"
                + question,
            },
        ],
        tokenize=True,
        add_generation_prompt=True,
    )
    return generate(model, tok, prompt=prompt, max_tokens=10).strip(), len(prompt)


def matches(actual, expected):
    return actual.strip().removesuffix(".").casefold() == expected.casefold()


def judge(case, ranked):
    return {
        method: set(case.evidence).issubset(ranges) for method, ranges in ranked.items()
    }


def summarize(rows):
    fields = {}
    for kind in sorted({r["kind"] for r in rows} | {"all"}):
        chosen = [r for r in rows if kind == "all" or r["kind"] == kind]
        result = {
            "questions": len(chosen),
            "all_evidence": {
                key: sum(r["retrieved"][key] for r in chosen)
                for key in chosen[0]["retrieved"]
            },
            "median_search_s": float(np.median([r["search_s"] for r in chosen])),
        }
        if "answers" in chosen[0]:
            result["correct"] = {
                key: sum(r["answers"][key]["correct"] for r in chosen)
                for key in chosen[0]["answers"]
            }
            result["correct_with_evidence"] = {
                key: sum(
                    r["answers"][key]["correct"] and r["retrieved"][key] for r in chosen
                )
                for key in chosen[0]["answers"]
                if key != "oracle"
            }
            for method in ("linked", "focused"):
                elapsed = [
                    r["search_s"] + r["answers"][method]["seconds"] for r in chosen
                ]
                result[f"median_{method}_s"] = float(np.median(elapsed))
                result[f"p95_{method}_s"] = float(np.percentile(elapsed, 95))
        fields[kind] = result
    return fields


def run(args):
    start = clock()
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tape, cases = make_cases(tok, n=args.tokens, split=args.split, plain=args.plain)
    packed = clock()
    encoder = PassageModel(args.dense)
    loaded = clock()
    passages = comments if args.plain else notes
    blob = encode_index(tape, passages(tok, tape), encoder)
    index = PassageIndex(tape, blob)
    indexed = clock()
    print(
        "Sealed",
        tape.size,
        "tokens;",
        len(index.spans),
        "passages;",
        len(blob),
        "index bytes",
        flush=True,
    )
    if not args.retrieval_only:
        from mlx_lm import load

        reranker = PassageModel(args.rank, rerank=True)
        reader = load(str(args.reader))
        mx.eval(reader[0].parameters())
    ready = clock()
    rows = []
    for i, case in enumerate(cases):
        t = clock()
        ranks = index.rank(case.question, encoder.query(case.question), K)
        elapsed = clock() - t
        row = {
            "kind": case.kind,
            "question": case.question,
            "expected": case.answer,
            "evidence": case.evidence,
            "ranks": ranks,
            "search_s": elapsed,
        }
        if not args.retrieval_only:
            answers = {}
            # The oracle is evaluated separately. It receives only the known evidence.
            methods = ["focused", "linked", "dense"]
            shift = i % len(methods)
            for method in [*methods[shift:], *methods[:shift], "oracle"]:
                if method == "oracle":
                    spans = case.evidence
                else:
                    spans = ranks["linked" if method == "focused" else method]
                begin = clock()
                docs = read_passages(tok, tape, spans)
                if method == "focused":
                    ranks[method], docs = focus(case.question, spans, docs, reranker)
                text, length = answer(reader, docs, case.question)
                answers[method] = {
                    "decoded": text,
                    "correct": matches(text, case.answer),
                    "prompt_tokens": length,
                    "seconds": clock() - begin,
                }
            row["answers"] = answers
        row["retrieved"] = judge(case, ranks)
        rows.append(row)
        if (i + 1) % 12 == 0:
            print(i + 1, summarize(rows)["all"], flush=True)
    files = {
        "tokenizer": args.model / "tokenizer.json",
        "dense": args.dense / "model.safetensors",
    }
    if not args.retrieval_only:
        files.update(
            rank=args.rank / "model.safetensors",
            reader=args.reader / "model.safetensors",
        )
    hashes = {}
    for label, path in files.items():
        with path.open("rb") as stream:
            hashes[label] = file_digest(stream, "sha256").hexdigest()
    return {
        "weights_and_tokenizer_sha256": hashes,
        "split": args.split,
        "tokens": tape.size,
        "candidate_source": "comments" if args.plain else "marked",
        "candidates": len(index.spans),
        "k": K,
        "tape_sha256": sha256(tape.data).hexdigest(),
        "tape_bytes": len(tape.data),
        "index_sha256": sha256(blob).hexdigest(),
        "index_bytes": len(blob),
        "tape_plus_index_bytes": len(tape.data) + len(blob),
        "fixture_seconds": packed - start,
        "encoder_load_s": loaded - packed,
        "index_s": indexed - loaded,
        "reader_load_s": ready - indexed,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "mlx": mx.__version__,
        "code_sha256": {
            name: sha256((SOURCE / name).read_bytes()).hexdigest()
            for name in ["ask_history.py", "evidence_cases.py", "semantic.py"]
        },
        "summary": summarize(rows),
        "questions": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, default=N)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--dense", type=Path, required=True)
    p.add_argument("--reader", type=Path)
    p.add_argument("--rank", type=Path)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument(
        "--plain",
        action="store_true",
        help="Use ordinary Python comments and omit log markers",
    )
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not args.retrieval_only and (not args.reader or not args.rank):
        p.error("Specify --reader and --rank, or --retrieval-only")
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Choose an unused output path in an existing directory")
    mx.set_cache_limit(64 << 20)
    result = run(args)
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(json.dumps(result["summary"], indent=2))
