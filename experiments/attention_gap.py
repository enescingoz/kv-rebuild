"""Measure local-vs-stock disagreement on identical 512-token boundaries.

Probe the next token of the source at each boundary with an available label.
On prompt branches use the stock continuation as input to both models so
later comparisons are never confounded by an earlier token disagreement.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from check_seek import step
from cone import carry
from dense_reference import (
    BLOCK,
    CONTEXT,
    QUESTIONS,
    digest,
    fingerprint,
    identity,
    prepare,
)
from direct_seek import predict
from experiment import encode
from native import DEFAULT_MODEL, State, load_model
from pages import STEP
from rewind import Cursor, rewind


def compare(model, hidden, expected):
    token, logits = predict(model, hidden)
    signature = fingerprint(logits)
    return {
        "token": token,
        "logits_sha256": signature,
        "same_prediction": token == expected["token"],
        "same_logits": signature == expected["logits_sha256"],
    }


def run(a):
    mx.set_cache_limit(32 << 20)
    stock = json.loads(a.native.read_bytes())
    if stock["method"] != "stock_mlx_lm" or len(stock["blocks"]) != CONTEXT // BLOCK:
        raise ValueError("Use the 131072-token stock reference")
    model, tok = load_model(a.model)
    tape, ids = prepare(tok, CONTEXT)
    info = identity(a.model, tape, ids)
    if info != stock["identity"]:
        raise ValueError("Different inputs, software or weights")
    tests = {}
    for question in stock["branches"]:
        tests.setdefault(question["prefix"], []).append(question)
    start = perf_counter()
    state = State()
    samples, branches = [], []
    for i, row in enumerate(ids.reshape(-1, STEP), 1):
        hidden, full = step(model, state, row)
        state = carry(full)
        end = i * STEP
        if end % BLOCK:
            continue
        ref = stock["blocks"][end // BLOCK - 1]
        sample = compare(model, hidden, ref)
        sample["end"] = end
        sample["next_id"] = int(ids[end]) if end < len(ids) else None
        samples.append(sample)
        if end in tests:
            sequential = Cursor(hidden[:, -1:, :], full, end)
            rebuilt = rewind(model, tape, end)
            if sequential.signature(model, 1) != rebuilt.signature(model, 1):
                raise ValueError(f"Local replay diverged at {end}")
            for case in tests[end]:
                q = case["question"]
                prompt = encode(tok, QUESTIONS[q])
                if len(prompt) != case["input_tokens"]:
                    raise ValueError("Question tokenizer mismatch")
                scores = []
                branch = rebuilt
                for expected in case["scores"]:
                    branch = branch.consume(model, prompt)
                    scores.append(compare(model, branch.hidden, expected))
                    prompt = [expected["token"]]
                branches.append({"prefix": end, "question": q, "scores": scores})
        if end % 8192 == 0:
            print(end, len(branches), round(perf_counter() - start, 2), flush=True)
    asked = [s for b in branches for s in b["scores"]]
    if len(branches) != len(stock["branches"]):
        raise ValueError("Skipped a question")
    return {
        "identity": info,
        "reference_sha256": digest(a.native),
        "elapsed_s": perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "replay_prefixes": sorted(tests),
        "summary": {
            "next_tokens_labeled": len(samples) - 1,
            "local_correct": sum(s["token"] == s["next_id"] for s in samples[:-1]),
            "stock_correct": sum(
                ref["token"] == s["next_id"]
                for ref, s in zip(stock["blocks"], samples, strict=True)
                if s["next_id"] is not None
            ),
            "source_positions": len(samples),
            "source_same_predictions": sum(s["same_prediction"] for s in samples),
            "source_same_logits": sum(s["same_logits"] for s in samples),
            "teacher_forced_positions": len(asked),
            "teacher_forced_same_predictions": sum(s["same_prediction"] for s in asked),
            "teacher_forced_same_logits": sum(s["same_logits"] for s in asked),
        },
        "samples": samples,
        "teacher_forced_branches": branches,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Choose a fresh output file")
    result = run(args)
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(result["summary"])
