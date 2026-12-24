"""Branch on frozen LongMemEval-S search results without mixing user histories.

One full local reference per archive, chosen by dataset order. Do not export
messages, generated text, raw token IDs or activation arrays. There is no QA
score here. We compare execution on exactly the same branch.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from check_seek import save_progress, state_digest, step
from cone import carry
from dense_reference import digest, fingerprint
from experiment import encode
from longmemeval import DATA_SHA, groups
from native import DEFAULT_MODEL, SINK, State, load_model
from pages import STEP, TAIL
from rewind import Cursor, History, resume_session


def reference(model, history, end):
    """Compute every block from relative position zero through the endpoint."""
    if not 0 < end <= history.size:
        raise ValueError("Bad reference endpoint")
    stop = (end + STEP - 1) // STEP * STEP
    ids = np.zeros(stop, dtype="<u4")
    length = min(stop, history.size)
    ids[:length] = history.read(0, length)
    state = State()
    for i, row in enumerate(ids.reshape(-1, STEP)):
        hidden, full = step(model, state, row)
        start = i * STEP
        if end <= start + STEP:
            n = end - start
            return Cursor(
                hidden[:, n - 1 : n, :], full.gather(np.arange(state.size + n)), end
            )
        state = carry(full)
    raise AssertionError("Missing endpoint")


def reread(model, history, end):
    """Recompute exactly the visible IDs in one pass, skipping evicted inputs."""
    if end <= STEP:
        ids = history.read(0, end)
    else:
        first = (end - 1) // STEP * STEP - TAIL
        ids = np.concatenate([history.read(0, SINK), history.read(first, end)])
    hidden, full = step(model, State(), ids)
    return Cursor(hidden[:, -1:, :], full, end)


def branch(model, cursor, question, steps):
    result = cursor.consume(model, question).signature(model, steps)
    tokens = result.pop("tokens")
    return {
        "start_kv": state_digest(cursor.cache),
        "start_hidden": fingerprint(cursor.hidden),
        "token_sha256": sha256(np.asarray(tokens, dtype="<u4").tobytes()).hexdigest(),
        **result,
    }


def check(model, tok, tape, spans, lo, hi, chosen, question, steps, audit):
    scope = History(tape, spans[lo][0], spans[hi - 1][1])
    prompt = encode(tok, "user: " + question + "\nassistant:")
    t = perf_counter()
    cursor = resume_session(model, tape, spans, lo, hi, chosen)
    ready = perf_counter() - t
    candidate = branch(model, cursor, prompt, steps)
    row = {
        "session": chosen,
        "end": cursor.end,
        "history_tokens": scope.size,
        "rewind_s": ready,
        "through_predictions_s": perf_counter() - t,
        "candidate": candidate,
    }
    if audit:
        started = perf_counter()
        control = reference(model, scope, cursor.end)
        row["sequential"] = branch(model, control, prompt, steps)
        row["sequential_s"] = perf_counter() - started
        bare = reread(model, scope, cursor.end)
        if bare.cache.size != cursor.cache.size:
            raise ValueError("Different visible positions")
        row["reread"] = branch(model, bare, prompt, steps)
    return row


def summary(rows):
    sampled = [r for r in rows if "sequential" in r]

    def equal(method, key):
        return sum(r[method][key] == r["sequential"][key] for r in sampled)

    return {
        "resumed": len(rows),
        "checked": len(sampled),
        "exact": sum(r["sequential"] == r["candidate"] for r in sampled),
        "reference_tokens": sum(r["end"] for r in sampled),
        "reference_s": sum(r["sequential_s"] for r in sampled),
        "median_rewind_s": median(r["rewind_s"] for r in rows),
        "median_through_predictions_s": median(
            r["through_predictions_s"] for r in rows
        ),
        "median_history_prefix": median(r["end"] for r in rows),
        "interior_positions": sum(r["end"] % STEP != 0 for r in rows),
        "reread_same_start_kv": equal("reread", "start_kv"),
        "reread_same_predictions": equal("reread", "token_sha256"),
        "reread_same_logits": equal("reread", "logits_sha256"),
    }


def run(args):
    ranks = json.loads(args.rankings.read_bytes())
    if (
        not ranks["complete"]
        or digest(args.data) != DATA_SHA
        or ranks["sha256"]["dataset"] != DATA_SHA
        or ranks["sha256"]["tokenizer"] != digest(args.model / "tokenizer.json")
    ):
        raise ValueError("Wrong data or tokenizer")
    rows = json.loads(args.data.read_bytes())
    # Retain just the predicted top session for each question. No grader fields.
    names = [r["row"] for r in ranks["queries"]]
    if names != list(range(len(rows))):
        raise ValueError("Unexpected ranking order")
    choices = [r["methods"]["fused"]["sessions"][0] for r in ranks["queries"]]
    mx.set_cache_limit(32 << 20)
    model, tok = load_model(args.model)
    identity = {
        "weights_sha256": digest(args.model / "model.safetensors"),
        "rankings_sha256": digest(args.rankings),
        "mlx": mx.__version__,
        "steps": args.steps,
        "audit_stride": args.audit_stride,
    }
    progress = args.out.with_suffix(".progress.json")
    results = []
    if progress.exists():
        saved = json.loads(progress.read_bytes())
        if saved["identity"] != identity:
            raise ValueError("Wrong checkpoint")
        results = saved["rows"]
    t = perf_counter()
    for pool, (tape, spans, _, test) in enumerate(groups(rows, tok)):
        if sha256(tape.data).hexdigest() != ranks["archives"][pool]["tape_sha256"]:
            raise ValueError("Archive mismatch")
        for position, (i, lo, hi) in enumerate(test):
            if i < len(results):
                if results[i]["row"] != i or results[i]["session"] != choices[i]:
                    raise ValueError("Bad checkpoint")
                continue
            audit = position == 0 and pool % args.audit_stride == 0
            item = check(
                model,
                tok,
                tape,
                spans,
                lo,
                hi,
                choices[i],
                rows[i]["question"],
                args.steps,
                audit,
            )
            results.append({"row": i, "pool": pool, **item})
            if audit or i == test[-1][0]:
                print(
                    pool,
                    len(results),
                    round(perf_counter() - t, 2),
                    summary(results)["exact"],
                    mx.get_peak_memory(),
                    flush=True,
                )
                save_progress(progress, {"identity": identity, "rows": results})
    if len(results) != len(rows):
        raise ValueError("Missing queries")
    report = {
        "identity": identity,
        "rows": results,
        "summary": summary(results),
        "peak_mlx_bytes": mx.get_peak_memory(),
    }
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    progress.unlink()
    print(report["summary"])
    if report["summary"]["exact"] != report["summary"]["checked"]:
        raise SystemExit("Mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("data", "rankings", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument(
        "--audit-stride",
        type=int,
        default=1,
        help="Audit the first question of every nth pool",
    )
    args = p.parse_args()
    if (
        args.audit_stride < 1
        or not 1 <= args.steps <= 16
        or args.out.exists()
        or not args.out.parent.is_dir()
    ):
        p.error("Invalid stride, steps or output path")
    run(args)
