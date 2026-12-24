"""Run a fixed set of count questions followed by an out-of-domain coverage test."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from amount_memory import SCREEN, candidates, cite, resolve
from check_seek import N
from cone import Tape
from contrast_memory_eval import digest, stream
from longmemeval import DATA_SHA, prepare
from memory_qa import evaluate
from native import DEFAULT_MODEL
from time_pack import inputs
from turn_calendar import timestamp

CASES = Path(__file__).parent / "fixtures/amounts.json"
NOW = "2024/03/12 (Tue) 14:00"


def predict(question, now, dates, sessions):
    action, facts = candidates(question, now, dates, sessions)
    result = resolve(action, facts, dates)
    amounts = [f.number for f in facts if f.action != "uncertain"]
    return result, {
        "ledger": result.value,
        "latest": amounts[-1] if amounts else None,
        "sum": sum(amounts) if amounts else None,
    }


def examples(tok, path):
    cases = json.loads(path.read_bytes())
    # Separate owners share one tape. Space successive turns across its length.
    histories = []
    for case in cases:
        dates = [e[0] for e in case["events"]]
        sessions = [
            [{"role": role, "content": text}] for _, role, text in case["events"]
        ]
        histories.append((case["question"], dates, sessions))
    pieces = sorted(
        (j, i, ids)
        for i, (_, dates, sessions) in enumerate(histories)
        for j, (ids, _) in enumerate(prepare(tok, dates, sessions))
    )
    # Each record belongs to one owner. Filler occupies unassigned ranges.
    filler = np.asarray(
        tok.encode(
            "Unrelated notes. A quiet day at the harbor.\n", add_special_tokens=False
        ).ids,
        dtype="<u4",
    )
    full = np.resize(filler, N)
    spans = [[] for _ in cases]
    for k, (_, i, ids) in enumerate(pieces):
        start = k * N // len(pieces)
        end = start + len(ids)
        if end > (k + 1) * N // len(pieces):
            raise ValueError("Overlapping entries")
        full[start:end] = ids
        spans[i].append((start, end))
    tape = Tape.build([full])
    if not np.array_equal(full, tape.read(0, N)):
        raise ValueError("Tape did not round-trip")
    rows = []
    for i, (question, dates, sessions) in enumerate(histories):
        result, predictions = predict(question, NOW, dates, sessions)
        refs = cite(result, tape, tok, spans[i], dates, sessions, NOW)
        rows.append(
            {
                "case": i,
                "predictions": predictions,
                "status": result.status,
                "citations": refs,
            }
        )
    labels = [r["expected"] for r in cases]
    return {
        "cases_sha256": digest(path),
        "tokens": N,
        "archive_bytes": len(tape.data),
        "archive_sha256": sha256(tape.data).hexdigest(),
        "scores": score(rows, labels),
        "rows": rows,
    }


def score(rows, labels):
    answerable = sum(y is not None for y in labels)
    metrics = {}
    for method in ("ledger", "latest", "sum"):
        right = wrong = refused = 0
        for row, expected in zip(rows, labels, strict=True):
            x = row["predictions"][method]
            if x is None:
                refused += int(expected is None)
            elif expected is not None and evaluate(str(x), expected)["exact"]:
                right += 1
            else:
                wrong += 1
        metrics[method] = {
            "correct_answers": right,
            "wrong_attempts": wrong,
            "correct_refusals": refused,
            "total_correct": right + refused,
        }
    return {
        "total": len(rows),
        "answerable": answerable,
        "metrics": metrics,
        "status": dict(sorted(Counter(r["status"] for r in rows).items())),
    }


def archived_sources(tok, result, now, dates, sessions):
    selected = sorted({f.session for f in result.sources})
    if not selected:
        return []
    if any(timestamp(dates[i]) > timestamp(now) for i in selected):
        raise ValueError("Future evidence")
    arrays = [
        ids
        for ids, _ in prepare(
            tok, [dates[i] for i in selected], [sessions[i] for i in selected]
        )
    ]
    tape = Tape.build(arrays)
    bounds = {}
    cursor = 0
    for i, ids in zip(selected, arrays, strict=True):
        bounds[i] = cursor, cursor + len(ids)
        cursor += len(ids)
    return cite(result, tape, tok, bounds, dates, sessions, now)


def transfer(data, tok):
    if digest(data) != DATA_SHA:
        raise ValueError("Expected pinned LongMemEval-S")
    rows = {}
    for i, row in enumerate(stream(data)):
        if SCREEN.search(row["question"]):
            q, now, dates, sessions = inputs(row)
            result, predictions = predict(q, now, dates, sessions)
            refs = archived_sources(tok, result, now, dates, sessions)
            rows[i] = {
                "predictions": predictions,
                "status": result.status,
                "sources": [f[0] for f in refs],
            }
    frozen = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    labels = []
    complete = 0
    for i, row in enumerate(stream(data)):
        if i in rows:
            answerable = not row["question_id"].endswith("_abs")
            labels.append(row["answer"] if answerable else None)
            cited = {row["haystack_session_ids"][j] for j in rows[i]["sources"]}
            if answerable and cited and set(row["answer_session_ids"]) <= cited:
                complete += 1
    return {
        "dataset_sha256": DATA_SHA,
        "predictions_sha256": frozen,
        "scores": score(list(rows.values()), labels),
        "complete_session_support": complete,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_MODEL / "tokenizer.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    start = perf_counter()
    tok = Tokenizer.from_file(str(args.tokenizer))
    out = {
        "code": {
            name: digest(Path(__file__).with_name(name))
            for name in ("amount_memory.py", "amount_trial.py")
        },
        "tokenizer_sha256": digest(args.tokenizer),
    }
    out["synthetic"] = examples(tok, CASES)
    out["holdout"] = examples(tok, CASES.with_name("amount-holdout.json"))
    out["transfer"] = transfer(args.data, tok)
    out["seconds"] = perf_counter() - start
    with args.out.open("x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    for name in ("synthetic", "holdout", "transfer"):
        print(name, out[name]["scores"])


if __name__ == "__main__":
    main()
