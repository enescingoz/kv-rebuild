"""Measure answer coverage and abstention under fixed evidence checks."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from tokenizers import Tokenizer

from check_seek import save_progress
from dense_reference import digest
from focused_qa import answer
from longmemeval import DATA_SHA, groups
from memory_qa import evaluate, units
from native import DEFAULT_MODEL
from ranked_roles import _SUFFIX, _SYSTEM
from stream_ranker import StreamRanker


def supported(ranker, evidence, question, date, reply):
    """Never see an answer label or a question type when deciding to abstain."""
    words = units(reply)
    if not words or words == ["unknown"]:
        return {"attempted": False, "verbatim": False, "verified": False}
    literal = evaluate(evidence, reply)["contains"]
    prompt = (
        _SYSTEM
        + "<Instruct>: Does the conversation provide enough evidence to support the "
        "proposed answer to the user's specific question? If any requested fact is "
        "missing, incorrect, or only a guess, answer no.\n<Query>: As of "
        + date
        + ", "
        + question
        + "\nProposed answer: "
        + reply
        + "\n<Document>: "
        + evidence
        + _SUFFIX
    )
    score = float(ranker._scores([prompt])[0])
    return {"attempted": True, "verbatim": literal, "verified": score > 0}


def summary(rows):
    methods = {
        "always": lambda r: r["attempted"],
        "verbatim": lambda r: r["verbatim"],
        "verifier": lambda r: r["verified"],
        "both": lambda r: r["verified"] and r["verbatim"],
    }
    stats = {}
    pos = [r for r in rows if not r["unanswerable"]]
    neg = [r for r in rows if r["unanswerable"]]
    for key, accept in methods.items():
        accepted = [r for r in pos if accept(r)]
        stats[key] = {
            "answerable": len(pos),
            "accepted_on_answerable": len(accepted),
            "unanswerable": len(neg),
            "correct_abstentions": sum(not accept(r) for r in neg),
            "exact": sum(r["exact"] for r in accepted),
            "contains": sum(r["contains"] for r in accepted),
            "mean_f1_counting_rejections_as_zero": mean(
                r["f1"] if accept(r) else 0.0 for r in pos
            )
            if pos
            else None,
        }
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for k in ("reader", "reranker", "data", "rankings", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir() or digest(a.data) != DATA_SHA:
        p.error("Use the pinned file and an unused report path")
    ranks = json.loads(a.rankings.read_bytes())
    inputs = {
        "dataset": DATA_SHA,
        "reader": digest(a.reader / "model.safetensors"),
        "reranker": digest(a.reranker / "model.safetensors"),
        "tokenizer": digest(a.model / "tokenizer.json"),
    }
    if not ranks["complete"] or any(v != ranks["sha256"][k] for k, v in inputs.items()):
        p.error("Use the same models and complete results")
    rows = json.loads(a.data.read_bytes())
    if [r["row"] for r in ranks["queries"]] != list(range(len(rows))):
        raise ValueError("Invalid retrieval order")
    inputs.update(
        rankings=digest(a.rankings),
        script=digest(Path(__file__)),
        reader_script=digest(Path(__file__).with_name("focused_qa.py")),
    )
    results = []
    report = {"sha256": inputs, "queries": results}
    mx.set_cache_limit(32 << 20)
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    ranker = StreamRanker(a.reranker)
    reader = load(str(a.reader))
    progress = a.out.with_suffix(".progress.json")
    for j, (tape, spans, _, test) in enumerate(groups(rows, tok)):
        if sha256(tape.data).hexdigest() != ranks["archives"][j]["tape_sha256"]:
            raise ValueError("Different archive")
        for i, lo, hi in test:
            row = rows[i]
            hits = ranks["queries"][i]["methods"]["fused"]["sessions"]
            reply, docs, _ = answer(
                reader,
                tape,
                tok,
                spans[lo:hi],
                hits,
                row["question"],
                row["question_date"],
            )
            t = perf_counter()
            record = supported(
                ranker, docs, row["question"], row["question_date"], reply
            )
            elapsed = perf_counter() - t
            absent = row["question_id"].endswith("_abs")
            record.update(evaluate(reply, None if absent else row["answer"]))
            record.update(row=i, unanswerable=absent, verify_s=elapsed)
            results.append(record)
        report.update(summary=summary(results), peak_mlx_bytes=mx.get_peak_memory())
        save_progress(progress, report)
        print(
            "pool",
            j + 1,
            "queries",
            len(results),
            report["summary"]["verifier"],
            flush=True,
        )
    if [r["row"] for r in results] != list(range(len(rows))):
        raise ValueError("Incomplete run")
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    progress.unlink()


if __name__ == "__main__":
    main()
