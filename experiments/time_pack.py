"""Prepare private, time-limited inputs for the cited reader without consulting labels."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from cited_reader import select
from cone import Tape
from contrast_memory_eval import digest, stream
from longmemeval import DATA_SHA, prepare
from native import DEFAULT_MODEL
from time_scope import rank, visible

SCRIPTS = (
    "time_pack",
    "time_scope",
    "turn_calendar",
    "contrast_memory",
    "lexical_archive",
    "cited_reader",
    "longmemeval",
    "cone",
)


def scripts():
    return {k: digest(Path(__file__).with_name(k + ".py")) for k in SCRIPTS}


def sample(tok, question, date, dates, sessions):
    """Only the top five in-scope sessions enter this question's local tape."""
    hits = rank(sessions, dates, question, date)[:5]
    if not set(hits) <= set(visible(dates, date)) or len(set(hits)) != len(hits):
        raise ValueError("Invalid ranked sessions")
    case = {"question": question, "date": date, "hits": hits, "records": []}
    if len(hits) < 5:
        return case
    dates = [dates[j] for j in hits]
    chosen = [sessions[j] for j in hits]
    docs = prepare(tok, dates, chosen)
    arrays = [x for x, _ in docs]
    tape = Tape.build(arrays)
    if not np.array_equal(tape.read(0, tape.size), np.concatenate(arrays)):
        raise ValueError("Turn pack corrupted")
    bounds = []
    end = 0
    for ids in arrays:
        bounds.append((end, end + len(ids)))
        end += len(ids)
    records = select(tape, tok, bounds, dates, chosen, list(range(5)), question)
    if not records:
        raise ValueError("Empty evidence")
    case.update(
        tape=sha256(tape.data).hexdigest(),
        tokens=tape.size,
        records=[{**r, "session": hits[r["session"]]} for r in records],
    )
    return case


def inputs(row):
    return (
        row["question"],
        row["question_date"],
        row["haystack_dates"],
        [
            [{"role": m["role"], "content": m["content"]} for m in messages]
            for messages in row["haystack_sessions"]
        ],
    )


def prepare_inputs(data, tokenizer, pack):
    if (
        not pack.name.endswith(".reader-pack.json")
        or pack.exists()
        or digest(data) != DATA_SHA
    ):
        raise ValueError(
            "Use the pinned dataset and a new private *.reader-pack.json path"
        )
    start = perf_counter()
    tok = Tokenizer.from_file(str(tokenizer))
    samples = []
    for row in stream(data):
        samples.append(sample(tok, *inputs(row)))
        if len(samples) % 50 == 0:
            print(len(samples), round(perf_counter() - start, 2), flush=True)
    if len(samples) != 500:
        raise ValueError("Incomplete dataset")
    out = {
        "scripts": scripts(),
        "data": DATA_SHA,
        "tokenizer": digest(tokenizer),
        "samples": samples,
    }
    with pack.open("x") as f:
        json.dump(out, f, ensure_ascii=False)
    return {k: v for k, v in out.items() if k != "samples"} | {
        "pack": digest(pack),
        "rows": len(samples),
        "insufficient": sum(len(s["hits"]) < 5 for s in samples),
        "records": sum(len(s["records"]) for s in samples),
        "tokens": sum(s.get("tokens", 0) for s in samples),
        "seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_MODEL / "tokenizer.json")
    for k in ("data", "pack", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.out == a.pack:
        p.error("Use different and unused file names")
    result = prepare_inputs(a.data, a.tokenizer, a.pack)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print({k: v for k, v in result.items() if k != "scripts"})
