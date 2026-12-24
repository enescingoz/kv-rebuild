"""Verify a shared dense prefix while answering several independent prompts."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

from check_seek import N
from cone import Tape
from dense_archive import ForkLayer
from dense_batch import LayerView
from dense_heads import split_step
from dense_reference import BLOCK, CONTEXT, QUESTIONS, digest, identity
from experiment import encode
from first_reply import CheckedArchive, ReplayCheck
from full_reference import settings
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS
from packed_kv import codec
from staged_dense import head


def generate(
    path, output, archive, workspace, prompts, tail, steps, last, step=split_step
):
    """Inputs have no reference answers. Each branch owns its mutable layer state."""
    n = archive.size
    if not prompts or not all(prompts.values()) or steps < 1 or len(tail) != BLOCK:
        raise ValueError("Need prompts, steps and the final history block")
    view = LayerView(archive, n)
    shorter = LayerView(archive, n - BLOCK)
    branches = [[ForkLayer(view, i, n) for i in range(LAYERS)] for _ in prompts]
    replay = [ForkLayer(shorter, i, shorter.end) for i in range(LAYERS)]
    inputs = [list(x) for x in prompts.values()]
    scores = {q: [] for q in prompts}
    timings = []
    for j in range(steps):
        start = perf_counter()
        if j == 0:
            predictions = step(
                path,
                output,
                view,
                [*branches, replay],
                [*inputs, tail],
                scratch=workspace,
            )
            if (
                predictions[-1] != last
                or workspace.compared != BLOCK * BYTES_PER_POSITION
            ):
                raise ValueError("Historical replay failed")
            predictions = predictions[:-1]
        else:
            predictions = step(path, output, view, branches, inputs, scratch=workspace)
        if (
            archive.packed_read != (j + 1) * archive.packed_bytes
            or archive.bytes_read != (j + 1) * n * BYTES_PER_POSITION
        ):
            raise ValueError("Expected one verified pass per generation step")
        for q, prediction in zip(prompts, predictions, strict=True):
            scores[q].append(prediction)
        inputs = [[p["token"]] for p in predictions]
        timings.append(perf_counter() - start)
    return [
        {
            "prefix": n,
            "question": q,
            "input_tokens": len(prompts[q]),
            "scores": scores[q],
        }
        for q in sorted(prompts)
    ], timings


def verify(audit, report, build_sha, info, context, results):
    n = info["tokens"]
    if not (
        audit["method"] == "stock_layer_audit"
        and audit["passed"] is True
        and audit["anchor_tokens"] == 0
        and audit["independently_computed_rows"] == n
        and audit["identity"] == info
        and audit["context"] == context
        and audit["build_sha256"] == build_sha
        and len(audit["layer_sha256"]) == LAYERS
        and audit["layer_sha256"]
        == [r["kv_sha256"] for r in report["segments"][-1]["layers"]]
        and audit["last"] == report["segments"][-1]["last"]
        and audit["predictions"] == 4 * len(QUESTIONS)
        and len(results) == len(QUESTIONS)
        and all(
            b["question"] == i and len(b["scores"]) == 4 and b["prefix"] == n
            for i, b in enumerate(results)
        )
        and results == audit["branches"]
    ):
        raise ValueError("Reference, layer digests or branch scores differ")


def run(args):
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    context = settings(args.model)
    codec()
    report = json.loads(args.build.read_bytes())
    tape = Tape((args.directory / "history.qbc").read_bytes())
    n = report["tokens_verified"]
    if tape.size != report["target_tokens"] or not BLOCK < n <= min(N, tape.size):
        raise ValueError("Unexpected history length")
    tokens = tape.read(0, n)
    if n != tape.size:
        tape = Tape.build([tokens])
    info = identity(args.model, tape, tokens)
    if info != report["identity"]:
        raise ValueError("Wrong model or prefix")
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    prompts = {i: encode(tok, q) for i, q in enumerate(QUESTIONS)}
    capacity = n + max(map(len, prompts.values())) + 3
    if capacity > CONTEXT and not args.extrapolate:
        raise ValueError("Explicit --extrapolate required")
    output = head(args.model)
    setup = perf_counter() - start
    trials = []
    for reverse in (False, True):
        if reverse:
            prompts = dict(reversed(list(prompts.items())))
        begin = perf_counter()
        with ThreadPoolExecutor(4) as pool:
            archive = CheckedArchive(args.directory, report, pool, True)
            if archive.size != n:
                raise ValueError("Unexpected endpoint")
            with ReplayCheck(capacity, keys_only=n > 16 * CONTEXT) as workspace:
                ready = perf_counter() - begin
                result, times = generate(
                    args.model,
                    output,
                    archive,
                    workspace,
                    prompts,
                    tokens[-BLOCK:].tolist(),
                    4,
                    report["segments"][-1]["last"],
                )
        elapsed = perf_counter() - begin
        trials.append(
            {
                "order": list(prompts),
                "first_s": ready + times[0],
                "total_s": elapsed,
                "step_s": times,
                "packed_bytes_read": archive.packed_read,
                "decoded_bytes": archive.bytes_read,
                "verified_kv_bytes": workspace.compared,
            }
        )
        print(list(prompts), round(elapsed, 3), archive.packed_read, flush=True)
        if not reverse:
            forward = result
        elif result != forward:
            raise ValueError("Outputs depend on branch order")
        del workspace, archive
        mx.clear_cache()
    # Never read expected continuations before finishing both generation orders.
    audit = json.loads(args.audit.read_bytes())
    build_sha = digest(args.build)
    verify(audit, report, build_sha, info, context, forward)
    return {
        "identity": info,
        "settings": context,
        "extrapolated": capacity > CONTEXT,
        "build_sha256": build_sha,
        "audit_sha256": digest(args.audit),
        "setup_s": setup,
        "packed_bytes": report["packed_bytes"],
        "peak_mlx_bytes": mx.get_peak_memory(),
        "trials": trials,
        "branches": forward,
        "order_invariant": True,
        "matched_predictions": 4 * len(prompts),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "build", "audit", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--extrapolate", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh report path")
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
