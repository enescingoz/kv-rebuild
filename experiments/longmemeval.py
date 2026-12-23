"""Measure complete session retrieval on LongMemEval-S, with and without 4M distractors.

Only the scoring function receives question labels. No dataset text is exported.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from check_seek import N, save_progress
from cone import Tape
from conversation_index import SessionIndex, build
from native import DEFAULT_MODEL
from semantic import PassageModel

DATA_SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"


def prepare(tok, dates, sessions):
    """Whitelist only date, speaker and content. Keep the original turn order."""
    texts, turns = [], []
    for date, messages in zip(dates, sessions, strict=True):
        lines = [date + "\n"]
        user = []
        for msg in messages:
            role, body = msg["role"], msg["content"]
            lines.append(f"{role}: {body}\n")
            if role == "user":
                user.append(body)
        texts.append("".join(lines))
        turns.append(user)
    tokens = tok.encode_batch(texts, add_special_tokens=False)
    return [
        (np.asarray(enc.ids, dtype="<u4"), user)
        for enc, user in zip(tokens, turns, strict=True)
    ]


def groups(rows, tok, size=N):
    """Pack complete adjacent histories, fill spare space from the next rows.

    Use cyclic order for the final pool. Each history is scored exactly once.
    """
    cursor = 0
    cache = {}
    while cursor < len(rows):
        spans, users, test = [], [], []
        ids = np.empty(size, dtype="<u4")
        i, offset = cursor, 0
        while offset < size:
            key = i % len(rows)
            if key not in cache:
                row = rows[key]
                cache[key] = prepare(
                    tok, row["haystack_dates"], row["haystack_sessions"]
                )
            docs = cache[key]
            if i >= cursor + len(rows):
                raise ValueError("Need more histories to form one pool")
            if sum(len(doc) for doc, _ in docs) > size:
                raise ValueError("History exceeds pool")
            first = len(spans)
            complete = True
            for doc, user in docs:
                stop = min(offset + len(doc), size)
                if stop - offset < len(doc):
                    complete = False
                    user = []  # only lexical search for the clipped distractor
                if offset == size:
                    break
                ids[offset:stop] = doc[: stop - offset]
                spans.append((offset, stop))
                users.append(user)
                offset = stop
            if complete and i < len(rows):
                test.append((i, first, len(spans)))
                del cache[key]
            i += 1
        if not test:
            raise ValueError("No scored histories")
        cursor += len(test)
        tape = Tape.build([ids])
        if not np.array_equal(ids, tape.read(0, size)):
            raise ValueError("Tape mismatch")
        yield tape, spans, users, test


def required_rank(ranking, row, start):
    """Worst rank of any needed session. Repeated IDs count once within their history."""
    needed = set(row["answer_session_ids"])
    if not needed:
        raise ValueError("Missing gold labels")
    sessions = row["haystack_session_ids"]
    for rank, i in enumerate(ranking, 1):
        j = int(i) - start
        if 0 <= j < len(sessions):
            needed.discard(sessions[j])
        if not needed:
            return rank
    raise ValueError("Missing gold session in candidate pool")


def score(row, start, scoped, pooled):
    return {
        pool: {
            method: required_rank(ranking, row, start)
            for method, ranking in ranks.items()
        }
        for pool, ranks in (("original", scoped), ("pooled", pooled))
    }


def measure(tape, spans, users, test, rows, tok, encoder):
    start = perf_counter()
    data = tape.read(0, tape.size)
    docs = (
        (tok.decode(data[a:b].tolist(), skip_special_tokens=False), u)
        for (a, b), u in zip(spans, users, strict=True)
    )
    blob = build(tape, spans, docs, encoder)
    index = SessionIndex(tape, blob)
    del data
    ready = perf_counter()
    group = {
        "tokens_verified": tape.size,
        "archive_bytes": len(tape.data),
        "index_bytes": len(blob),
        "sessions": len(spans),
        "histories": len(test),
        "index_s": ready - start,
        "tape_sha256": sha256(tape.data).hexdigest(),
    }
    results = []
    for i, lo, hi in test:
        row = rows[i]
        if row["question_id"].endswith("_abs"):
            continue
        q = row["question"]
        begin = perf_counter()
        dense = index.semantic(encoder.query(q))
        pooled = index.rank(q, dense)
        ranked = perf_counter()
        fetched = 0
        for hit in pooled["hybrid"][:5]:
            ids = tape.read(*index.span(hit))
            tok.decode(ids.tolist(), skip_special_tokens=False)
            fetched += len(ids)
        end = perf_counter()
        scoped = index.rank(q, dense, lo, hi)
        results.append(
            {
                "row": i,
                "type": row["question_type"],
                "rank_ms": round((ranked - begin) * 1000, 2),
                "read_ms": round((end - begin) * 1000, 2),
                "read_tokens": fetched,
                **score(row, lo, scoped, pooled),
            }
        )
    return group, results


def summarize(results):
    def counts(items):
        return {
            "n": len(items),
            **{
                pool: {
                    method: [
                        sum(r[pool][method] <= k for r in items) for k in (1, 5, 10)
                    ]
                    for method in ("bm25", "dense", "hybrid")
                }
                for pool in ("original", "pooled")
            },
        }

    return {
        "k": [1, 5, 10],
        "all": counts(results),
        "by_type": {
            kind: counts([r for r in results if r["type"] == kind])
            for kind in sorted({r["type"] for r in results})
        },
        "median_rank_ms": median(r["rank_ms"] for r in results),
        "median_read_ms": median(r["read_ms"] for r in results),
        "median_read_tokens": median(r["read_tokens"] for r in results),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--dense", type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--limit", type=int, help="stop after this many archives for a smoke test"
    )
    args = p.parse_args()
    progress = args.out.with_suffix(".progress.json")
    if (
        args.out.exists()
        or progress.exists()
        or not args.out.parent.is_dir()
        or (args.limit is not None and args.limit < 1)
    ):
        p.error("Use a positive limit and unused output path in an existing directory")
    raw = args.data.read_bytes()
    if sha256(raw).hexdigest() != DATA_SHA:
        p.error("Expected the pinned LongMemEval-S cleaned file")
    rows = json.loads(raw)
    del raw
    mx.set_cache_limit(64 << 20)
    encoder = PassageModel(args.dense)
    encoder.tok.enable_truncation(max_length=128)
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    archives, results = [], []
    report = {
        "data_sha256": DATA_SHA,
        "encoder_sha256": sha256(
            (args.dense / "model.safetensors").read_bytes()
        ).hexdigest(),
        "tokenizer_sha256": sha256(
            (args.model / "tokenizer.json").read_bytes()
        ).hexdigest(),
        "archives": archives,
        "queries": results,
    }
    for tape, spans, users, test in groups(rows, tok):
        group, answers = measure(tape, spans, users, test, rows, tok, encoder)
        archives.append(group)
        results.extend(answers)
        report.update(summary=summarize(results), complete=test[-1][0] + 1 == len(rows))
        save_progress(progress, report)
        print(
            len(archives),
            "archives",
            len(results),
            "scored",
            round(group["index_s"], 2),
            "s",
            flush=True,
        )
        if len(archives) == args.limit:
            break
    if args.limit is None and (
        not report["complete"]
        or len(results) != 470
        or len({r["row"] for r in results}) != 470
    ):
        raise RuntimeError("Incomplete LongMemEval-S coverage")
    with args.out.open("x") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    progress.unlink()


if __name__ == "__main__":
    main()
