"""Run the cited reader on a private pack. Only open the answer key after inference."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from unicodedata import normalize

import mlx.core as mx
from mlx_lm import load

import cited_reader
from check_seek import save_progress
from dense_reference import digest
from longmemeval import DATA_SHA
from memory_qa import evaluate, units


def score(samples, predictions, rows, rankings):
    for i, (sample, pred, row, rank) in enumerate(
        zip(samples, predictions, rows, rankings, strict=True)
    ):
        if (sample["question"], sample["date"], rank["row"]) != (
            row["question"],
            row["question_date"],
            i,
        ):
            raise ValueError("Misaligned question or ranking")
        refs = pred["indices"]
        records = sample["records"]
        if (
            pred["status"] not in ("unknown", "answered", "invalid")
            or (pred["status"] == "answered") != bool(refs)
            or bool(pred["text"]) != bool(refs)
            or any(type(j) is not int or not 0 <= j < len(records) for j in refs)
            or len(set(refs)) != len(refs)
        ):
            raise ValueError("Inconsistent reply")
        result = {
            "row": i,
            "type": row["question_type"],
            "archive": sample["archive"],
            "prompt": pred["prompt"],
            "status": pred["status"],
            "seconds": pred["seconds"],
            "unanswerable": row["question_id"].endswith("_abs"),
            "sources": [],
        }
        sessions = set()
        labelled = set()
        quotes = []
        for j in refs:
            item = records[j]
            s, t = item["session"], item["turn"]
            if s not in rank["methods"]["fused"]["sessions"] or t < 0:
                raise ValueError("Source outside the retrieved sessions")
            msg = row["haystack_sessions"][s][t]
            if (
                item["date"] != row["haystack_dates"][s]
                or item["role"] != msg["role"]
                or not item["text"]
                or item["text"] not in normalize("NFC", msg["content"])
            ):
                raise ValueError("Source does not match the original turn")
            key = row["haystack_session_ids"][s]
            sessions.add(key)
            if msg.get("has_answer") is True:
                labelled.add(key)
            quotes.append(item["text"])
            result["sources"].append({k: item[k] for k in ("session", "turn", "span")})
        if not result["unanswerable"]:
            required = set(row["answer_session_ids"])
            if not required:
                raise ValueError("No evidence labels")
            metrics = evaluate(pred["text"], row["answer"])
            result.update(
                exact=metrics["exact"],
                f1=metrics["f1"],
                all_sessions=required <= sessions,
                labelled_turns=required <= labelled,
                answer_in_source=any(
                    evaluate(q, pred["text"])["contains"] for q in quotes
                )
                if units(pred["text"])
                else False,
            )
        yield result


def summary(items):
    pos = [r for r in items if not r["unanswerable"]]
    neg = [r for r in items if r["unanswerable"]]
    return {
        "positive": len(pos),
        "negative": len(neg),
        "answered": sum(r["status"] == "answered" for r in pos),
        "unknown": sum(r["status"] == "unknown" for r in pos),
        "correct_refusal": sum(r["status"] == "unknown" for r in neg),
        "invalid": sum(r["status"] == "invalid" for r in items),
        "verified_spans": sum(len(r["sources"]) for r in items),
        "exact": sum(r["exact"] for r in pos),
        "mean_f1": mean(r["f1"] for r in pos) if pos else None,
        "median_s": median(r["seconds"] for r in items),
        **{
            k: sum(r[k] for r in pos)
            for k in ("all_sessions", "labelled_turns", "answer_in_source")
        },
        **{
            "exact_with_" + k: sum(r[k] and r["exact"] for r in pos)
            for k in ("all_sessions", "labelled_turns", "answer_in_source")
        },
    }


def run(args):
    pack = json.loads(args.pack.read_bytes())
    if (
        pack["dataset"] != DATA_SHA
        or pack["rankings"] != digest(args.rankings)
        or pack["selection_code"] != digest(Path(cited_reader.__file__))
    ):
        raise ValueError("Pack and source inputs differ")
    samples = pack["samples"]
    private = args.pack.with_suffix(".progress.json")
    inputs = {
        "dataset": DATA_SHA,
        "pack": digest(args.pack),
        "rankings": pack["rankings"],
        "script": digest(Path(__file__)),
        "pack_code": pack["pack_code"],
        "selection_code": pack["selection_code"],
        "reader": {
            p.name: digest(p)
            for p in sorted(args.reader.iterdir())
            if p.suffix in {".json", ".jinja", ".safetensors"}
        },
    }
    if "model.safetensors" not in inputs["reader"]:
        raise ValueError("Use a local MLX checkpoint")
    state = {"sha256": inputs, "predictions": [], "peak_mlx_bytes": 0}
    if private.exists():
        state = json.loads(private.read_bytes())
        if state["sha256"] != inputs or len(state["predictions"]) > len(samples):
            raise ValueError("Checkpoint mismatch")
    mx.set_cache_limit(32 << 20)
    preds = state["predictions"]
    reader = load(str(args.reader))
    for item in samples[len(preds) :]:
        start = perf_counter()
        result = cited_reader.ask(
            reader, item["records"], item["date"], item["question"]
        )
        result.pop("sources")
        result["seconds"] = perf_counter() - start
        preds.append(result)
        if len(preds) % 10 == 0 or len(preds) == len(samples):
            state["peak_mlx_bytes"] = max(state["peak_mlx_bytes"], mx.get_peak_memory())
            save_progress(private, state)
            print(
                len(preds),
                round(sum(r["seconds"] for r in preds), 2),
                sum(r["status"] == "invalid" for r in preds),
                "invalid",
                state["peak_mlx_bytes"],
                flush=True,
            )
    del reader
    mx.clear_cache()
    if digest(args.data) != DATA_SHA:
        raise ValueError("Wrong answer key")
    items = list(
        score(
            samples,
            preds,
            json.loads(args.data.read_bytes()),
            json.loads(args.rankings.read_bytes())["queries"],
        )
    )
    report = {
        "sha256": inputs,
        "peak_mlx_bytes": state["peak_mlx_bytes"],
        "summary": summary(items),
        "queries": items,
    }
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    private.unlink()
    print(report["summary"])


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "rankings", "pack", "reader", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    cli = p.parse_args()
    if cli.out.exists() or not cli.out.parent.is_dir():
        p.error("Choose a new report path")
    run(cli)
