"""Select archived messages without an encoder, reranker or answer model.

The token archive uses Qwen's vocabulary. Search uses only a compressed word
index for the authorized history, turn boundaries and the user's question.
"""

import argparse
import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

from contrast_memory import ContrastIndex, build
from contrast_memory_eval import digest, pools
from message_rank import rank
from message_trial import coverage


def index_history(sessions):
    """Take only speaker and body at ingestion. Never store a question or answer key."""

    def messages():
        for session in sessions:
            if not session or any(
                m["role"] not in ("user", "assistant") for m in session
            ):
                raise ValueError("Expected trusted roles in nonempty sessions")
            yield [(m["role"] == "user", m["content"]) for m in session]

    return build(messages())


def search(tape, tokenizer, spans, dates, sessions, index, question):
    """Use an index bound to this history. Check every selected span on the tape."""
    import cited_reader

    if len(index.offsets) != len(spans) + 1 or not len(spans) == len(sessions) == len(
        dates
    ):
        raise ValueError("Scope mismatch")
    order = index.rank(question)["speaker"].tolist()
    hits = order[:5]
    records = cited_reader.select(
        tape, tokenizer, spans, dates, sessions, hits, question
    )
    lexical = rank(records, hits, question, overlap_only=True)
    weighted = rank(records, hits, question)
    return order, records, lexical, weighted


def measure(rows, plans):
    from longmemeval import required_rank

    totals = Counter()
    questions = []
    for row, (j, order, records, lexical, weighted) in zip(rows, plans, strict=True):
        item = {
            "row": len(questions),
            "archive": j,
            "type": row["question_type"],
            "unanswerable": row["question_id"].endswith("_abs"),
        }
        # 'fused' is the existing reader's input field. Only lexical scores were used.
        result = {"sessions": order[:5]}
        if not item["unanswerable"]:
            needed = required_rank(order, row, 0)
            result["own"] = needed
            totals["positive"] += 1
            for k in (5, 10):
                totals[f"sessions{k}"] += needed <= k
            picks = {
                "shown": lexical,
                "overlap5": lexical[:5],
                "overlap10": lexical[:10],
                "weighted5": weighted[:5],
                "weighted10": weighted[:10],
            }
            item["coverage"] = {
                k: coverage(row, records, ids)["complete"] for k, ids in picks.items()
            }
            totals.update(item["coverage"])
        item["methods"] = {"fused": result}
        questions.append(item)
    return totals, questions


def run(a):
    import mlx.core as mx
    from tokenizers import Tokenizer

    mx.set_default_device(mx.cpu)
    import cited_reader
    from longmemeval import DATA_SHA, groups

    sha = {"dataset": digest(a.data), "tokenizer": digest(a.tokenizer)}
    ref = json.loads(a.layout.read_bytes())
    if (
        sha["dataset"] != DATA_SHA
        or ref["data_sha256"] != DATA_SHA
        or sha["tokenizer"] != ref["tokenizer_sha256"]
        or not ref["complete"]
    ):
        raise ValueError("Use the pinned dataset, tokenizer and original layout")
    # Only pool geometry and tape digests are used from this point onward.
    layout = ref["archives"]
    del ref
    tok = Tokenizer.from_file(str(a.tokenizer))
    keys = {
        p: digest(Path(__file__).with_name(p + ".py"))
        for p in (
            "lexical_archive",
            "contrast_memory",
            "message_rank",
            "longmemeval",
            "cited_reader",
            "message_trial",
        )
    }
    inputs = {**sha, "layout": digest(a.layout), **keys}
    state = {
        "inputs": inputs,
        "queries": [],
        "samples": [],
        "archives": [],
        "totals": {},
        "search_ms": [],
    }
    if a.progress.exists():
        state = json.loads(a.progress.read_bytes())
        if state["inputs"] != inputs or len(state["samples"]) != len(state["queries"]):
            raise ValueError("Different checkpoint")
    for j, (batch, cursor) in enumerate(pools(a.data, layout)):
        if j < len(state["archives"]):
            continue
        if cursor != len(state["samples"]):
            raise ValueError("Incomplete question sequence")
        started = perf_counter()
        tape, spans, _, tests = next(groups(batch, tok))
        group = layout[j]
        # The last pool may include complete wrapped histories as distractors.
        tests = tests[: group["histories"]]
        if (
            len(tests) != group["histories"]
            or tape.size != 4194304
            or len(spans) != group["sessions"]
            or sha256(tape.data).hexdigest() != group["tape_sha256"]
        ):
            raise ValueError("Different archive reconstruction")
        plans = []
        index_bytes = 0
        for i, lo, hi in tests:
            row = batch[i]
            sessions = row["haystack_sessions"]
            blob = index_history(sessions)
            index_bytes += len(blob)
            index = ContrastIndex(blob)
            start = perf_counter()
            order, records, lexical, weighted = search(
                tape,
                tok,
                spans[lo:hi],
                row["haystack_dates"],
                sessions,
                index,
                row["question"],
            )
            state["search_ms"].append((perf_counter() - start) * 1000)
            plans.append((j, order, records, lexical, weighted))
            state["samples"].append(
                {
                    "archive": j,
                    "question": row["question"],
                    "date": row["question_date"],
                    "records": [records[k] for k in sorted(lexical[:10])],
                }
            )
        # All selections in this pool are fixed before scoring annotations.
        totals, queries = measure(batch[: len(tests)], plans)
        for q in queries:
            q["row"] += cursor
        state["queries"].extend(queries)
        state["totals"] = Counter(state["totals"]) + totals
        state["archives"].append(
            {
                k: group[k]
                for k in (
                    "tokens_verified",
                    "sessions",
                    "histories",
                    "archive_bytes",
                    "tape_sha256",
                )
            }
            | {
                "index_bytes_scored_histories": index_bytes,
                "seconds": perf_counter() - started,
            }
        )
        tmp = a.progress.with_suffix(a.progress.suffix + ".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(a.progress)
        print(
            j + 1, len(state["samples"]), round(perf_counter() - started, 2), flush=True
        )
    if (
        len(state["queries"]) != 500
        or len(state["archives"]) != 13
        or state["totals"]["positive"] != 470
    ):
        raise ValueError("Incomplete corpus")
    report = {
        "method": "lexical_speaker",
        "complete": True,
        "sha256": inputs,
        "queries": state["queries"],
        "archives": state["archives"],
        "totals": state["totals"],
        "median_search_ms": median(state["search_ms"]),
    }
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    pack = {
        "dataset": DATA_SHA,
        "rankings": digest(a.out),
        "samples": state["samples"],
        "pack_code": digest(Path(__file__)),
        "selection_code": digest(Path(cited_reader.__file__)),
    }
    with a.pack.open("x") as f:
        json.dump(pack, f)
    print(report["totals"], report["median_search_ms"], digest(a.pack))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "out", "pack", "progress"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path.home() / "models/Qwen2.5-1.5B/tokenizer.json",
    )
    p.add_argument("--layout", type=Path, default=Path("runs/dev/longmemeval.json"))
    a = p.parse_args()
    if (
        a.out.exists()
        or a.pack.exists()
        or len({f.resolve() for f in [a.progress, a.out, a.pack]}) != 3
    ):
        p.error("Use separate private and public paths with new output files")
    run(a)
