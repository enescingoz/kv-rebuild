"""Ask at three cutoffs in one synthetic 4M-token archive with two revised facts."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx_lm import load
from tokenizers import Tokenizer

from check_seek import N
from cone import Tape
from dense_reference import digest
from longmemeval import prepare
from memory_qa import units
from native import DEFAULT_MODEL
from reader_choices import answer
from time_scope import rank

BASE = "2024/03/01 (Fri) 09:00"
EARLY = "2024/03/02 (Sat) 11:00"
LATE = "2024/03/02 (Sat) 13:00"
CUTOFFS = ["2024/03/02 (Sat) 10:59", EARLY, LATE]
CASES = [
    ("What color is the Cedar team badge now?", "amber", "violet"),
    ("Which city hosts the Juniper workshop now?", "Lisbon", "Kyoto"),
]


def entry(i):
    """Deterministic background records. Target sessions are far apart."""
    targets = {
        31: (EARLY, "The Cedar team badge color is amber."),
        8191: (EARLY, "The Juniper workshop is in Lisbon."),
        16381: (LATE, "We changed the Cedar team badge color. It is now violet."),
        24571: (LATE, "The Juniper workshop moved. It is now in Kyoto."),
    }
    if i in targets:
        return targets[i]
    colors = ("red", "blue", "orange", "green")
    cities = ("Cairo", "Dublin", "Oslo", "Manila", "Riga")
    return BASE, " ".join(
        f"Team R{i:05} has a {colors[(i + j) % 4]} badge for workshop {j} in {cities[(i + j) % 5]}. "
        f"The record number is {i * 4 + j}."
        for j in range(4)
    )


def archive(tok, n=N):
    dates, sessions, bounds, chunks = [], [], [], []
    used = 0
    while used < n:
        batch = [entry(len(dates) + j) for j in range(128)]
        stamps = [date for date, _ in batch]
        texts = [[{"role": "user", "content": text}] for _, text in batch]
        for (ids, _), date, session in zip(
            prepare(tok, stamps, texts), stamps, texts, strict=True
        ):
            size = min(n - used, len(ids))
            if size < len(ids):
                # Keep the partial tail in the tape, outside all session spans.
                chunks.append(ids[:size])
                used += size
                break
            dates.append(date)
            sessions.append(session)
            bounds.append((used, used + size))
            chunks.append(ids)
            used += size
            if used == n:
                break
    tape = Tape.build(chunks)
    ids = np.concatenate(chunks)
    if tape.size != n or not np.array_equal(tape.read(0, n), ids):
        raise ValueError("Incorrect archived tokens")
    return tape, bounds, dates, sessions


def run(a):
    mx.set_cache_limit(16 << 20)
    tok = Tokenizer.from_file(str(a.tokenizer))
    start = perf_counter()
    tape, bounds, dates, sessions = archive(tok)
    if len(dates) <= 24571:
        raise ValueError("Missing update in this tokenizer")
    preparation = perf_counter() - start
    hashes = {
        "reader": digest(a.reader / "model.safetensors"),
        "tokenizer": digest(a.tokenizer),
        "tape": sha256(tape.data).hexdigest(),
    }
    reader = load(str(a.reader))
    results = []
    for date in CUTOFFS:
        for question, _, _ in CASES:
            start = perf_counter()
            hits = rank(sessions, dates, question, date)[:5]
            ranked = perf_counter()
            decision = answer(
                reader, tape, tok, bounds, dates, sessions, hits, question, date
            )
            ended = perf_counter()
            sources = [s["session"] for s in decision["sources"]]
            if not set(sources) <= set(hits) or any(dates[x] > date for x in hits):
                raise ValueError("Unauthorized session")
            results.append(
                {
                    "date": date,
                    "hits": hits,
                    "status": decision["status"],
                    "sources": sources,
                    "text": decision["text"],
                    "rank_s": ranked - start,
                    "reader_s": ended - ranked,
                }
            )
            print(len(results), decision["status"], round(ended - start, 2), flush=True)
    for i, r in enumerate(results):
        t, q = divmod(i, len(CASES))
        target = (None, (31, 8191), (16381, 24571))[t]
        text = r.pop("text")
        if target is None:
            r["correct"] = r["status"] == "unknown"
        else:
            r["correct"] = units(text) == units(CASES[q][t])
            r["retrieved"] = target[q] in r["hits"]
            r["cited"] = target[q] in r["sources"]
    return {
        "sha256": hashes,
        "scripts": {
            s: digest(Path(__file__).with_name(s + ".py"))
            for s in (
                "time_stream",
                "time_scope",
                "reader_choices",
                "cited_reader",
                "bounded_citations",
                "focused_qa",
                "contrast_memory",
            )
        },
        "tokens": tape.size,
        "tape_bytes": len(tape.data),
        "sessions": len(sessions),
        "partial_tail": N - bounds[-1][1],
        "target_offsets": [bounds[i][0] for i in (31, 8191, 16381, 24571)],
        "preparation_s": preparation,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_MODEL / "tokenizer.json")
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new report name")
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
