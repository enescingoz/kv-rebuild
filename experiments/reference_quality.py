"""Score the original BF16 final states saved by a full-width, from-zero audit.

CPU only. The saved file ends with the private branches, which are never used
as targets. Output covers one next-token decision per adjacent pair of IDs.
"""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from dense_reference import BLOCK, CONTEXT, digest, identity, measure, prepare
from full_reference import settings
from native import DEFAULT_MODEL, LAYERS
from staged_dense import HIDDEN, head

BIN = 8192


def checked_source(args, info, control, native):
    meta = json.loads((args.checkpoint / "audit.json").read_bytes())
    inputs = meta["inputs"]
    if (
        control["method"] != "stock_layer_audit"
        or not control["passed"]
        or control["anchor_tokens"]
        or control["anchor_sha256"] is not None
        or control["independently_computed_rows"] != info["tokens"]
        or inputs["identity"] != info
        or info != control["identity"]
        or control["context"] != settings(args.model)
        or inputs["implementation"]
        != digest(Path(__file__).with_name("full_reference.py"))
        or inputs["anchor"] is not None
        or inputs["build"] != control["build_sha256"]
        or inputs["probe"] != control["probe_sha256"]
        or len(meta["hashes"]) != LAYERS
        or meta["hashes"] != control["layer_sha256"]
        or len(native["blocks"]) * BLOCK != CONTEXT
    ):
        raise ValueError("Expected the original from-zero reference checkpoint")
    source = args.checkpoint / f"hidden-{LAYERS}.bf16"
    extra = sum(b["input_tokens"] + len(b["scores"]) - 1 for b in control["branches"])
    if (
        source.stat().st_size != (info["tokens"] + extra) * 2 * HIDDEN
        or digest(source) != meta["sha256"]
    ):
        raise ValueError("Incomplete or changed reference data")
    return source, meta["sha256"]


def score_tile(logits, labels):
    n = len(labels)
    if logits.ndim != 2 or not n or not n <= logits.shape[0] <= n + 1:
        raise ValueError("Expected one prediction per adjacent pair")
    values = logits[:n].astype(mx.float32)
    y = mx.array(labels, dtype=mx.int32)
    correct = mx.argmax(values, axis=-1) == y
    selected = mx.take_along_axis(values, y[:, None], axis=-1).squeeze(-1)
    loss = mx.logsumexp(values, axis=-1) - selected
    mx.eval(loss, correct)
    return np.asarray(correct), np.asarray(loss)


def restore(path, inputs):
    if path is None or not path.exists():
        return [], [], 0.0
    doc = json.loads(path.read_bytes())
    payload = doc["data"]
    if (
        doc["sha256"]
        != sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        or payload["inputs"] != inputs
    ):
        raise ValueError("Different or damaged progress checkpoint")
    scores, checks = payload["scores"], payload["checks"]
    end = len(scores) * BLOCK
    if (
        end % BIN
        or end > inputs["identity"]["tokens"]
        or [r["offset"] for r in scores] != list(range(0, end, BLOCK))
        or [r["end"] for r in checks]
        != [
            i
            for i in range(BLOCK, end + 1, BLOCK)
            if i <= CONTEXT or i == inputs["identity"]["tokens"]
        ]
    ):
        raise ValueError("Incomplete progress checkpoint")
    return scores, checks, payload["elapsed_s"]


def save(path, inputs, rows, checks, elapsed):
    if path is None:
        return
    payload = {"inputs": inputs, "scores": rows, "checks": checks, "elapsed_s": elapsed}
    doc = {
        "sha256": sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
        "data": payload,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc))
    tmp.replace(path)


def run(args):
    start = perf_counter()
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(16 << 20)
    control = json.loads(args.control.read_bytes())
    native = json.loads(args.native.read_bytes())
    n = control["identity"]["tokens"]
    if n != 2 * CONTEXT or n % BIN:
        raise ValueError("Use the 262144-position control")
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tape, ids = prepare(tok, n, args.ids)
    info = identity(args.model, tape, ids)
    first, original = prepare(tok, CONTEXT, args.ids)
    if (
        not np.array_equal(ids[:CONTEXT], original)
        or identity(args.model, first, original) != native["identity"]
    ):
        raise ValueError("Different native reference")
    source, key = checked_source(args, info, control, native)
    output = head(args.model)
    inputs = {
        "identity": info,
        "control_sha256": digest(args.control),
        "native_sha256": digest(args.native),
        "checkpoint_sha256": key,
        "head_device": "cpu",
        "scorer_sha256": digest(Path(__file__)),
    }
    rows, checks, previous = restore(args.progress, inputs)
    offset = len(rows) * BLOCK
    with source.open("rb") as f:
        f.seek(offset * HIDDEN * 2)
        for i in range(offset, n, BLOCK):
            raw = np.fromfile(f, dtype="<u2", count=BLOCK * HIDDEN)
            x = mx.array(raw.reshape(1, BLOCK, HIDDEN)).view(mx.bfloat16)
            norm = output.norm(x)
            mx.eval(norm)
            if i < CONTEXT or i + BLOCK == n:
                goal = native["blocks"][i // BLOCK] if i < CONTEXT else control["last"]
                score = measure(output, norm)
                checks.append(
                    {
                        "end": i + BLOCK,
                        "hidden_match": score["hidden_sha256"] == goal["hidden_sha256"],
                        "logits_match": score["logits_sha256"] == goal["logits_sha256"],
                        "token_match": score["token"] == goal["token"],
                    }
                )
            hits = []
            losses = []
            for j in range(0, BLOCK, 128):
                logits = output.embed_tokens.as_linear(norm[:, j : j + 128])[0]
                labels = ids[i + j + 1 : min(i + j + 129, n)]
                hit, loss = score_tile(logits, labels)
                hits.extend(hit.tolist())
                losses.extend(loss.tolist())
                del logits
            m = len(hits)
            if m != min(BLOCK, n - i - 1) or not math.isfinite(sum(losses)):
                raise ValueError("Invalid reference score")
            rows.append(
                {
                    "offset": i,
                    "targets": m,
                    "correct": sum(hits),
                    "within_block": sum(hits[: BLOCK - 1]),
                    "nll_sum": sum(losses),
                }
            )
            if (i + BLOCK) % BIN == 0:
                save(
                    args.progress,
                    inputs,
                    rows,
                    checks,
                    previous + perf_counter() - start,
                )
                print(
                    i + BLOCK,
                    sum(r["correct"] for r in rows[-BIN // BLOCK :]),
                    round(perf_counter() - start, 2),
                    flush=True,
                )
    if sum(r["targets"] for r in rows) != n - 1:
        raise ValueError("Incomplete predictions")
    return {
        **inputs,
        "resumed_at": offset,
        "scores": rows,
        "checks": checks,
        "elapsed_s": previous + perf_counter() - start,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "native", "checkpoint", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--ids", type=Path)
    p.add_argument(
        "--progress", type=Path, help="Separate, resumable CPU progress file"
    )
    a = p.parse_args()
    if a.progress and (
        a.progress.resolve() == a.out.resolve() or not a.progress.parent.is_dir()
    ):
        p.error("Use a separate progress path")
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Use a fresh output path")
    result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
