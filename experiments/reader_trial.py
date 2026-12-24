"""Compare local readers with the same questions and retrieved LongMemEval-S turns.

The pack step is separate so that the query process need not load the full dataset.
Only the scoring stage reads answer keys. Keep the input pack and partials private.
"""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from tokenizers import Tokenizer

import focused_qa
from check_seek import save_progress
from dense_reference import digest
from longmemeval import DATA_SHA, groups
from memory_qa import evaluate
from native import DEFAULT_MODEL


def select(tape, tok, bounds, hits):
    if len(hits) != 5 or len(set(hits)) != 5:
        raise ValueError("Need five distinct session positions")
    docs = []
    for i in hits:
        if not 0 <= i < len(bounds):
            raise ValueError("Session outside allowed history")
        ids = tape.read(*bounds[i])
        docs.append(tok.decode(ids.tolist(), skip_special_tokens=False))
    return docs


def pack(args):
    ranks = json.loads(args.rankings.read_bytes())
    if (
        digest(args.data) != DATA_SHA
        or not ranks["complete"]
        or ranks["sha256"]["dataset"] != DATA_SHA
        or digest(args.model / "tokenizer.json") != ranks["sha256"]["tokenizer"]
    ):
        raise ValueError("Use pinned LongMemEval-S, tokenizer and complete rankings")
    rows = json.loads(args.data.read_bytes())
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    samples = []
    for j, (tape, spans, _, test) in enumerate(groups(rows, tok)):
        if sha256(tape.data).hexdigest() != ranks["archives"][j]["tape_sha256"]:
            raise ValueError("Different archive")
        for i, lo, hi in test:
            row = rows[i]
            query = ranks["queries"][i]
            if query["row"] != i or i != len(samples):
                raise ValueError("Question order changed")
            docs = select(
                tape, tok, spans[lo:hi], query["methods"]["fused"]["sessions"]
            )
            samples.append(
                {
                    "date": row["question_date"],
                    "question": row["question"],
                    "evidence": focused_qa.focus(row["question"], docs),
                }
            )
        print("archive", j + 1, "questions", len(samples), flush=True)
    if len(samples) != len(rows) or len(samples) != len(ranks["queries"]):
        raise ValueError("Missing questions")
    with args.pack.open("x") as f:
        json.dump({"rankings_sha256": digest(args.rankings), "samples": samples}, f)


def score(predictions, samples, labels, queries):
    results = []
    for pred, sample, row, query in zip(
        predictions, samples, labels, queries, strict=True
    ):
        if (sample["date"], sample["question"]) != (
            row["question_date"],
            row["question"],
        ):
            raise ValueError("Unaligned prediction")
        if query["row"] != len(results):
            raise ValueError("Unaligned ranking")
        absent = row["question_id"].endswith("_abs")
        gold = None if absent else row["answer"]
        stats = evaluate(pred["text"], gold)
        stats.update(
            row=len(results),
            type=row["question_type"],
            unanswerable=absent,
            prompt=pred["prompt"],
            read_and_generate_s=pred["seconds"],
        )
        if not absent:
            stats["reference_in_evidence"] = evaluate(sample["evidence"], gold)[
                "contains"
            ]
            stats["exact_with_sessions"] = (
                stats["exact"] and query["methods"]["fused"]["own"] <= 5
            )
        results.append(stats)
    return results


def trial(args):
    bundle = json.loads(args.pack.read_bytes())
    if (
        digest(args.rankings) != bundle["rankings_sha256"]
        or digest(args.data) != DATA_SHA
    ):
        raise ValueError("Unexpected question or ranking file")
    inputs = {
        "pack": digest(args.pack),
        "rankings": digest(args.rankings),
        "dataset": DATA_SHA,
        "prompt_script": digest(Path(focused_qa.__file__)),
        "script": digest(Path(__file__)),
        "reader": {
            p.name: digest(p)
            for p in sorted(args.reader.iterdir())
            if p.suffix in {".json", ".jinja", ".safetensors"}
        },
    }
    if "model.safetensors" not in inputs["reader"]:
        raise ValueError("Use a local MLX checkpoint")
    samples = bundle["samples"]
    partial = args.pack.with_suffix(".progress.json")
    state = {"sha256": inputs, "predictions": []}
    if partial.exists():
        state = json.loads(partial.read_bytes())
        if state["sha256"] != inputs:
            raise ValueError("Inputs changed since checkpoint")
    preds = state["predictions"]
    mx.set_cache_limit(32 << 20)
    reader = load(str(args.reader))
    for item in samples[len(preds) :]:
        start = perf_counter()
        text, n = focused_qa.short_answer(
            reader, item["date"], item["question"], item["evidence"]
        )
        preds.append({"text": text, "seconds": perf_counter() - start, "prompt": n})
        if len(preds) % 10 == 0 or len(preds) == len(samples):
            state["peak_mlx_bytes"] = max(
                mx.get_peak_memory(), state.get("peak_mlx_bytes", 0)
            )
            save_progress(partial, state)
            print(
                len(preds),
                round(sum(r["seconds"] for r in preds), 2),
                state["peak_mlx_bytes"],
                flush=True,
            )
    del reader
    mx.clear_cache()
    results = score(
        preds,
        samples,
        json.loads(args.data.read_bytes()),
        json.loads(args.rankings.read_bytes())["queries"],
    )
    report = {
        "sha256": inputs,
        "summary": focused_qa.summarize(results),
        "queries": results,
        "peak_mlx_bytes": state["peak_mlx_bytes"],
    }
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    partial.unlink()
    print(report["summary"]["all"])


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="mode", required=True)
    for action in ("pack", "trial"):
        cmd = commands.add_parser(action)
        for k in ("data", "rankings", "pack"):
            cmd.add_argument("--" + k, type=Path, required=True)
        if action == "pack":
            cmd.add_argument("--model", type=Path, default=DEFAULT_MODEL)
        else:
            cmd.add_argument("--reader", type=Path, required=True)
            cmd.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.mode == "pack":
        if args.pack.exists():
            p.error("Choose a new private input path")
        pack(args)
    else:
        if args.out.exists() or not args.out.parent.is_dir():
            p.error("Choose a fresh report path")
        trial(args)


if __name__ == "__main__":
    main()
