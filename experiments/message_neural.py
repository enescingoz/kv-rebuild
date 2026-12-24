"""CPU MiniLM scoring of existing authorized excerpts, before reading any labels."""

import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

from citation_audit import digest
from contrast_memory_eval import stream
from message_rank import rank
from message_trial import coverage, totals


def relevance(model, records, question):
    """Use the frozen pair classifier, preserving the excerpt's original index."""
    pairs = [(question, r["role"].title() + ": " + r["text"]) for r in records]
    order = sorted(range(len(records)), key=lambda i: len(pairs[i][1]))
    scores = [None] * len(records)
    for k in range(0, len(order), 8):
        batch = order[k : k + 8]
        for i, value in zip(batch, model([pairs[j] for j in batch]), strict=True):
            if not math.isfinite(value):
                raise ValueError("Non-finite relevance")
            scores[i] = float(value)
    return scores


def combine(lexical, scores):
    """Compare pair scoring and equal-weight reciprocal rank fusion."""
    if sorted(lexical) != list(range(len(scores))) or not all(
        map(math.isfinite, scores)
    ):
        raise ValueError("Expected one lexical rank and one score per excerpt")
    neural = sorted(lexical, key=lambda i: -scores[i])
    weights = [0.0] * len(scores)
    for order in (lexical, neural):
        for pos, i in enumerate(order):
            weights[i] += 1 / (5 + pos)
    return neural, sorted(lexical, key=lambda i: -weights[i])


def infer(a, samples, rankings, hashes):
    import mlx.core as mx

    from semantic import PassageModel

    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(16 << 20)
    model = PassageModel(a.model, rerank=True)
    state = {"inputs": hashes, "scores": [], "seconds": 0.0}
    if a.progress.exists():
        state = json.loads(a.progress.read_bytes())
        if state["inputs"] != hashes or len(state["scores"]) > len(samples):
            raise ValueError("Different MiniLM run")
    orders = []
    start = perf_counter()
    elapsed = state["seconds"]
    for i, (sample, ranking) in enumerate(zip(samples, rankings, strict=True)):
        records = sample["records"]
        question = sample["question"]
        lexical = rank(
            records,
            ranking["methods"]["fused"]["sessions"],
            question,
            overlap_only=True,
        )
        if i == len(state["scores"]):
            state["scores"].append(relevance(model, records, question))
            if (i + 1) % 10 == 0:
                state["seconds"] = elapsed + perf_counter() - start
                tmp = a.progress.with_suffix(a.progress.suffix + ".tmp")
                tmp.write_text(json.dumps(state))
                tmp.replace(a.progress)
                print(i + 1, round(state["seconds"], 2), flush=True)
        orders.append(combine(lexical, state["scores"][i]))
    return orders, state["seconds"]


def run(a):
    pack = json.loads(a.pack.read_bytes())
    ranks = json.loads(a.rankings.read_bytes())
    hashes = {
        "pack": digest(a.pack),
        "rankings": digest(a.rankings),
        "minilm": digest(a.model / "model.safetensors"),
        "tokenizer": digest(a.model / "tokenizer.json"),
        "script": digest(Path(__file__)),
        "semantic": digest(Path(__file__).with_name("semantic.py")),
    }
    if (
        not ranks["complete"]
        or hashes["rankings"] != pack["rankings"]
        or len(pack["samples"]) != 500
    ):
        raise ValueError("Different inputs")
    ordered, elapsed = infer(a, pack["samples"], ranks["queries"], hashes)
    # The lexical control binds these precise inputs to an independent source audit.
    control = json.loads(a.control.read_bytes())
    verified = control["sha256"]
    hashes = {
        **hashes,
        "control": digest(a.control),
        "data": digest(a.data),
        "trial": digest(a.trial),
    }
    if any(
        verified[k] != hashes[k] for k in ("trial", "data", "pack", "rankings")
    ) or any(
        digest(Path(__file__).with_name(name + ".py")) != verified[k]
        for k, name in (
            ("rank_code", "message_rank"),
            ("script", "message_trial"),
            ("terms_code", "contrast_memory"),
        )
    ):
        raise ValueError("Different source audit")
    results = []
    previous = json.loads(a.trial.read_bytes())
    for row, sample, old, (model, fused) in zip(
        stream(a.data), pack["samples"], previous["queries"], ordered, strict=True
    ):
        if row["question_id"].endswith("_abs"):
            continue
        m = len(old["sources"])
        picks = {
            "minilm": model[:m],
            "fused": fused[:m],
            "minilm5": model[:5],
            "fused5": fused[:5],
            "minilm10": model[:10],
            "fused10": fused[:10],
        }
        scores = {
            k: coverage(row, sample["records"], indices) for k, indices in picks.items()
        }
        results.append(
            {"model": {"complete": old["labelled_turns"], "count": m}, **scores}
        )
    stats = totals(results)
    original = stats.pop("model")
    if len(results) != 470 or any(
        v != control["scores"]["model"][k] for k, v in original.items()
    ):
        raise ValueError("Trial changed")
    return {
        "sha256": hashes,
        "questions": len(results),
        "seconds": elapsed,
        "scores": stats,
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "data",
        "rankings",
        "trial",
        "pack",
        "model",
        "control",
        "progress",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.progress.resolve() == a.out.resolve():
        p.error("Use a new report path and a separate checkpoint")
    report = run(a)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["scores"])
