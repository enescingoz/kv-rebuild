"""Repeat only malformed replies from a frozen cited-reader run, then score changes."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx_lm import load

import bounded_citations
import citation_trial
import cited_reader
from check_seek import save_progress
from dense_reference import digest
from longmemeval import DATA_SHA


def selected(samples, previous):
    if len(samples) != len(previous) or any(
        r["row"] != i or r["archive"] != sample["archive"]
        for i, (r, sample) in enumerate(zip(previous, samples, strict=True))
    ):
        raise ValueError("Frozen trial and input pack have different questions")
    return [i for i, r in enumerate(previous) if r["status"] == "invalid"]


def merge(samples, previous, retries, labels, ranks):
    """Preserve every untouched row. The original scorer checks the global index."""
    chosen = selected(samples, previous)
    if [r["row"] for r in retries] != chosen:
        raise ValueError("Replay must cover exactly the invalid rows, in order")
    updates = {r["row"]: r for r in retries}
    # Keep global row numbering for the original scorer. The score of a placeholder
    # is discarded, since the original answers were never stored in the report.
    blank = {
        "status": "unknown",
        "text": "",
        "indices": [],
        "prompt": 0,
        "seconds": 0.0,
    }
    ordered = [updates.get(i, blank) for i in range(len(samples))]
    scored = citation_trial.score(samples, ordered, labels, ranks)
    for i, (old, new) in enumerate(zip(previous, scored, strict=True)):
        if any(old[k] != new[k] for k in ("row", "archive", "type", "unanswerable")):
            raise ValueError("Question differs from original run")
        if i not in updates:
            yield old
            continue
        if old["prompt"] != new["prompt"] or old["sources"] or old.get("exact"):
            raise ValueError("Expected malformed reply with the same prompt")
        new["retry_s"] = new["seconds"]
        new["seconds"] += old["seconds"]
        yield new


def run(a):
    prior = json.loads(a.trial.read_bytes())
    samples = json.loads(a.pack.read_bytes())["samples"]
    hashes = prior["sha256"]
    if (
        hashes["pack"] != digest(a.pack)
        or hashes["dataset"] != DATA_SHA
        or hashes["rankings"] != digest(a.rankings)
        or hashes["script"] != digest(Path(citation_trial.__file__))
        or hashes["selection_code"] != digest(Path(cited_reader.__file__))
        or hashes["reader"]
        != {
            p.name: digest(p)
            for p in a.reader.iterdir()
            if p.suffix in {".json", ".jinja", ".safetensors"}
        }
        or "model.safetensors" not in hashes["reader"]
        or "retry_code" in hashes
        or prior["summary"] != citation_trial.summary(prior["queries"])
    ):
        raise ValueError(
            "Use the original trial with its unchanged reader, inputs and scorer"
        )
    chosen = selected(samples, prior["queries"])
    inputs = {
        **hashes,
        "trial": digest(a.trial),
        "retry_code": digest(Path(__file__)),
        "mask_code": digest(Path(bounded_citations.__file__)),
    }
    state = {"sha256": inputs, "predictions": [], "peak_mlx_bytes": 0}
    private = a.out.with_suffix(".progress.json")
    if private.exists():
        state = json.loads(private.read_bytes())
        rows = [r["row"] for r in state["predictions"]]
        if state["sha256"] != inputs or rows != chosen[: len(rows)]:
            raise ValueError("Different retry checkpoint")
    mx.set_cache_limit(32 << 20)
    reader = load(str(a.reader))
    preds = state["predictions"]
    for i in chosen[len(preds) :]:
        item = samples[i]
        start = perf_counter()
        reply = bounded_citations.retry(
            reader, item["records"], item["date"], item["question"]
        )
        reply.pop("sources")
        preds.append(dict(reply, row=i, seconds=perf_counter() - start))
        if len(preds) % 5 == 0 or len(preds) == len(chosen):
            state["peak_mlx_bytes"] = max(state["peak_mlx_bytes"], mx.get_peak_memory())
            save_progress(private, state)
            print(
                len(preds),
                "of",
                len(chosen),
                "remaining invalid",
                sum(x["status"] == "invalid" for x in preds),
                flush=True,
            )
    del reader
    mx.clear_cache()
    if digest(a.data) != DATA_SHA:
        raise ValueError("Wrong answer key")
    items = list(
        merge(
            samples,
            prior["queries"],
            preds,
            json.loads(a.data.read_bytes()),
            json.loads(a.rankings.read_bytes())["queries"],
        )
    )
    report = {
        "sha256": inputs,
        "peak_mlx_bytes": state["peak_mlx_bytes"],
        "retried": len(chosen),
        "summary": citation_trial.summary(items),
        "queries": items,
    }
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    private.unlink(missing_ok=True)
    print(report["summary"])


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("trial", "reader", "pack", "rankings", "data", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    cli = p.parse_args()
    if cli.out.exists() or not cli.out.parent.is_dir():
        p.error("Use a fresh output path")
    run(cli)
