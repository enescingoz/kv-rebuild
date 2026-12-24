"""Verify the subject of each previously extracted quote with an independent ranker."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from contrast_memory_eval import digest
from quoted_reports import METHODS as PLAIN
from quoted_reports import chat, choose, extract, locate
from ranked_roles import _SUFFIX, _SYSTEM, TopicRanker
from report_pairs import SEED, measure, run_case
from time_check import fingerprint

RANKER = "27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b"
POLICIES = ("raw", "yes", "strong", "supported")
INSTRUCTION = (
    "Does this statement directly answer the question with the proposed quote? "
    "Require the exact same subject and property. Different wording is fine. "
    "A similar object, a different location or an unrelated use of the same word is not a match."
)


class Saved:
    def __init__(self, fixtures, baseline):
        state = json.loads(baseline.with_suffix(".progress.json").read_bytes())
        report = json.loads(baseline.read_bytes())
        key = state["key"]
        if (
            key != report["inputs"]
            or key["data"] != digest(fixtures)
            or key["seed"] != SEED
            or any(
                digest(Path(__file__).with_name(k + ".py")) != v
                for k, v in key["scripts"].items()
            )
            or len(state["rows"]) != report["distinct_prompts"]
        ):
            raise ValueError("Wrong source trial")
        self.rows = state["rows"]
        self.expected = report["outputs"]
        self.checks = {}

    def get(self, question, text):
        k = fingerprint(chat(question, text))
        quote = locate(text, self.rows[k]["answer"])
        if quote:
            a, b = quote
            self.checks[k] = (question, text, text[a:b])
        return quote


def prompt(q, text, span):
    payload = (
        json.dumps({"statement": text, "proposed_quote": span}, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    question = q.replace("<", "\\u003c").replace(">", "\\u003e")
    return (
        _SYSTEM
        + "<Instruct>: "
        + INSTRUCTION
        + "\n<Query>: "
        + question
        + "\n<Document>: "
        + payload
        + _SUFFIX
    )


def filtered(question, records, now, saved, scores):
    found = extract(question, records, now, saved, None)
    return [
        replace(
            q, relevance=scores[fingerprint(chat(question, records[q.index]["text"]))]
        )
        for q in found
    ]


def verify(records, now, quotes, direction, method):
    if method not in POLICIES:
        raise ValueError("Unknown policy")
    if any(not np.isfinite(q.relevance) for q in quotes):
        raise ValueError("Invalid evidence score")
    threshold = {"raw": -np.inf, "yes": 0.0, "strong": 2.0, "supported": -2.0}[method]
    accepted = [q for q in quotes if q.relevance > threshold]
    # If the user specifically asks for the latest report, removing a
    # borderline update can expose an old one. Refuse that fallback.
    if method == "supported" and accepted:
        if max(q.relevance for q in accepted) <= 0:
            return None
        best = choose(records, now, accepted, direction, "report_time")
        if best is None or best.relevance <= 0:
            return None
        return best
    return choose(records, now, accepted, direction, "report_time")


def run(a):
    start = perf_counter()
    mx.set_cache_limit(16 << 20)
    saved = Saved(a.fixtures, a.baseline)
    # Reconstruct the original answers exactly. Neither markers nor labels
    # are supplied to the reranker. Inputs are fixed before scoring.
    items = json.loads(a.fixtures.read_bytes())
    inputs = [
        {k: r[k] for k in ("reports", "distractors", "question", "paraphrase")}
        for r in items
    ]
    before = [
        run_case(i, x, saved, None, extract=extract, choose=choose, methods=PLAIN)
        for i, x in enumerate(inputs)
    ]
    if fingerprint(before) != saved.expected:
        raise ValueError("Changed quote trial")
    if digest(a.ranker / "model.safetensors") != RANKER:
        raise ValueError("Use the pinned 0.6B model")
    model = TopicRanker(a.ranker)
    scores = {}
    keys = sorted(saved.checks)
    for j in range(0, len(keys), 4):
        batch = keys[j : j + 4]
        out = model._scores([prompt(*saved.checks[k]) for k in batch])
        scores.update({k: float(s) for k, s in zip(batch, out, strict=True)})
        if (j + 4) % 32 == 0:
            print(
                j + len(batch), len(keys), round(perf_counter() - start, 2), flush=True
            )
    trials = [
        run_case(i, x, saved, scores, extract=filtered, choose=verify, methods=POLICIES)
        for i, x in enumerate(inputs)
    ]
    frozen = fingerprint(trials)
    report = measure(items, trials, POLICIES)
    if report["raw"] != measure(items, before, PLAIN)["report_time"]:
        raise ValueError("Baseline changed")
    return {
        "dataset": digest(a.fixtures),
        "baseline": digest(a.baseline),
        "original": saved.expected,
        "ranker": RANKER,
        "tokenizer": digest(a.ranker / "tokenizer.json"),
        "stories": len(items),
        "verifications": len(keys),
        "margins": fingerprint(scores),
        "answers": frozen,
        "script": digest(Path(__file__)),
        "scores": report,
        "elapsed_s": perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("ranker", "baseline", "fixtures", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use an unused report path")
    output = run(a)
    with a.out.open("x") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
