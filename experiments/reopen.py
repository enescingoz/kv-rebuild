"""Pack a UTF-8 file, then branch with local or disk-backed dense attention."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from cone import Tape
from dense_reference import CONTEXT
from dense_session import build as dense_build
from dense_session import resume as dense_resume
from event_memory import EventMemory, build_events
from experiment import encode
from native import DEFAULT_MODEL, load_model
from ranked_roles import RankedRoles, TopicRanker
from rewind import Engine, QuotedTokens, Roles, answer, rewind
from semantic import PassageModel


def pack(tok, text):
    ids = encode(tok, text)
    tape = Tape.build([ids])
    recovered = tape.read(0, tape.size)
    if not np.array_equal(ids, recovered):
        raise ValueError("Token round trip failed")
    if tok.decode(recovered.tolist(), skip_special_tokens=False) != text:
        raise ValueError("Tokenizer changed the text")
    return tape


def locate(tok, tape, args):
    if args.end is not None:
        if not 0 < args.end <= tape.size:
            raise ValueError("Token offset out of range")
        return args.end
    if args.quote is not None:
        locator = QuotedTokens(tape)
        query = encode(tok, args.quote)
    else:
        encoder = PassageModel(args.dense)
        blob = args.events.read_bytes()
        reader = EventMemory(tok, tape, blob, encoder)
        ranker = TopicRanker(args.reranker)
        locator = Roles(RankedRoles(reader, ranker.bidirectional))
        query = args.question
    found = Engine(None, tape, locator).find(query)
    if len(found) != 1:
        raise ValueError(
            f"Found {len(found)} spans. Use a unique match or specify --end."
        )
    return found[0][1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    sub = p.add_subparsers(dest="action", required=True)
    create = sub.add_parser(
        "pack",
        help="Write a verified token archive, optionally indexing assignment comments",
    )
    create.add_argument("source", type=Path)
    compute = sub.add_parser(
        "precompute", help="Write a private dense KV cache for an existing tape"
    )
    compute.add_argument("archive", type=Path)
    compute.add_argument("--dense-cache", type=Path, required=True)
    resume = sub.add_parser(
        "resume",
        help="Predict after a token count, exact token phrase or matching assignment",
    )
    for cmd in (create, resume):
        cmd.add_argument("archive", type=Path)
        cmd.add_argument("--dense", type=Path)
        cmd.add_argument("--events", type=Path)
    target = resume.add_mutually_exclusive_group(required=True)
    target.add_argument("--end", type=int, help="Number of original tokens to retain")
    target.add_argument(
        "--quote", help="Exact token subsequence including leading whitespace"
    )
    target.add_argument(
        "--question", help="English assignment question used only to locate a note"
    )
    resume.add_argument("--reranker", type=Path)
    resume.add_argument(
        "--dense-cache",
        type=Path,
        help="Use a precomputed dense cache within the stock context",
    )
    resume.add_argument(
        "--suffix",
        default="",
        help="Append this text as a new continuation before generating",
    )
    resume.add_argument("--steps", type=int, default=16)
    resume.add_argument(
        "--answer",
        action="store_true",
        help="Also ask Qwen for a name from the restored state (six generated tokens)",
    )
    args = p.parse_args()
    mx.set_cache_limit(48 << 20)
    if args.action == "pack":
        if bool(args.events) != bool(args.dense):
            p.error("Use both --events and --dense for an optional index")
        if args.archive.exists() or (
            args.events
            and (
                args.events.exists() or args.events.resolve() == args.archive.resolve()
            )
        ):
            p.error("Use new, distinct output paths")
        tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        tape = pack(tok, args.source.read_bytes().decode("utf8"))
        index = None
        if args.events:
            index = build_events(tok, tape, PassageModel(args.dense))
        with args.archive.open("xb") as f:
            f.write(tape.data)
        if index is not None:
            with args.events.open("xb") as f:
                f.write(index)
        result = {
            "tokens": tape.size,
            "archive_bytes": len(tape.data),
            "index_bytes": len(index or b""),
        }
    elif args.action == "precompute":
        tape = Tape(args.archive.read_bytes())
        if (
            args.dense_cache.exists()
            or not args.dense_cache.parent.is_dir()
            or not 0 < tape.size <= CONTEXT
        ):
            p.error(f"Choose a new directory and a tape with 1 to {CONTEXT} positions")
        model, _ = load_model(args.model)
        result = dense_build(model, args.model, tape, args.dense_cache)
    else:
        if args.dense_cache and args.answer:
            p.error(
                "Use --suffix to append a question to a dense branch. --answer is a local QA control."
            )
        if args.answer and (not args.question or args.suffix):
            p.error("--answer requires --question and no --suffix")
        if not 1 <= args.steps <= 256:
            p.error("Use 1 to 256 steps")
        if args.question is not None and not (
            args.events and args.dense and args.reranker
        ):
            p.error("For --question specify --events, --dense and --reranker")
        tape = Tape(args.archive.read_bytes())
        tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        try:
            end = locate(tok, tape, args)
        except ValueError as e:
            p.error(str(e))
        if args.dense_cache:
            if not 0 < tape.size <= CONTEXT:
                p.error(f"Dense caches require at most {CONTEXT} positions")
            model, tok = load_model(args.model)
            try:
                result = dense_resume(
                    model,
                    args.model,
                    tape,
                    args.dense_cache,
                    end,
                    encode(tok, args.suffix),
                    args.steps,
                )
            except ValueError as e:
                p.error(str(e))
            result["text"] = tok.decode(result["tokens"], skip_special_tokens=False)
        else:
            model, tok = load_model(args.model)
            cursor = rewind(model, tape, end)
            if args.suffix:
                cursor = cursor.consume(model, encode(tok, args.suffix))
            pred = cursor.signature(model, args.steps)
            if args.answer:
                pred["answer"] = answer(model, tok, cursor.cache, args.question)
            result = {
                "attention": "local",
                "end": end,
                "suffix_tokens": cursor.end - end,
                "text": tok.decode(pred["tokens"], skip_special_tokens=False),
                **pred,
            }
    print(
        json.dumps({**result, "tape_sha256": sha256(tape.data).hexdigest()}, indent=2)
    )


if __name__ == "__main__":
    main()
