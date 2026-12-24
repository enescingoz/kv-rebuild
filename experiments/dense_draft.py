"""Verify short-window drafts with fewer disk reads and unchanged BF16 call shapes.

This is one-shot greedy speculation. At the first disagreement keep the full
model's correction, truncate each layer and finish with ordinary dense decoding.
"""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx_lm.models.cache import KVCache
from tokenizers import Tokenizer

from dense_archive import DenseArchive, ForkLayer, verify_scores
from dense_batch import LayerView, step
from dense_reference import BLOCK, QUESTIONS, digest, measure, prepare
from experiment import encode
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS, load_model
from staged_dense import MAX, decoder, head


def propose(model, tape, prefix, query, count):
    """Use only the most recent 512 prompt tokens and the new question."""
    history = tape.read(max(0, prefix - BLOCK), prefix).tolist()
    caches = [KVCache() for _ in model.layers]
    draft = []
    for _ in range(count):
        prompt = [draft[-1]] if draft else history + query
        h = model(mx.array(prompt, dtype=mx.int32)[None], cache=caches)
        logits = model.embed_tokens.as_linear(h[:, -1:, :])
        token = mx.argmax(logits, axis=-1)
        mx.eval(token)
        draft.append(int(token.item()))
    return draft


def verified_length(scores, draft):
    if len(scores) != len(draft) + 1:
        raise ValueError("The verifier must make one extra prediction")
    for i, token in enumerate(draft):
        if token != scores[i]["token"]:
            return i + 1
    return len(scores)


def rollback(layers, keep):
    """Retain KV for the query and verified draft inputs, excluding a wrong guess."""
    for layer in layers:
        if not 0 < keep <= layer.offset - layer.prefix:
            raise ValueError("Invalid suffix trim")
        layer.tail = tuple(mx.contiguous(x[:, :, :keep, :]) for x in layer.tail)
        layer.offset = layer.prefix + keep
        mx.eval(layer.tail)


def verify(path, output, archive, prefix, query, draft):
    start = perf_counter()
    before = archive.bytes_read
    view = LayerView(archive, prefix)
    layers = [ForkLayer(view, i, prefix) for i in range(LAYERS)]
    inputs = [query] + [[t] for t in draft]
    if prefix + len(query) + len(draft) > archive.size:
        raise ValueError("Out of bounds")
    states = [
        output.embed_tokens(mx.array(ids, dtype=mx.int32)[None]) for ids in inputs
    ]
    for i, c in enumerate(layers):
        block = decoder(path, i)
        view.select(i)
        # Preserve the serial decoder's matrix shapes and attention reduction
        # order. At this layer, draft IDs are inputs available in advance.
        for j, ids in enumerate(inputs):
            states[j] = block(
                states[j], mask="causal" if len(ids) > 1 else None, cache=c
            )
            mx.eval(states[j], c.tail)
        view.clear()
        del block
    guesses = [measure(output, output.norm(h)) for h in states]
    keep = verified_length(guesses, draft)
    scores = guesses[:keep]
    first = perf_counter() - start
    if keep < len(guesses):
        rollback(layers, len(query) + keep - 1)
        while len(scores) < len(guesses):
            result = step(path, output, view, [layers], [[scores[-1]["token"]]])
            scores.append(result[0])
    elapsed = perf_counter() - start
    read = archive.bytes_read - before
    if read != prefix * BYTES_PER_POSITION * (1 + len(draft) + 1 - keep):
        raise ValueError("Inconsistent cache read volume")
    return {
        "prefix": prefix,
        "draft": draft,
        "accepted": keep - 1,
        "scores": scores,
        "first_verification_s": first,
        "verification_s": elapsed,
        "read_bytes": read,
        "serial_bytes": prefix * BYTES_PER_POSITION * len(scores),
    }


def run(a):
    mx.set_cache_limit(12 << 20)
    reference = json.loads(a.reference.read_bytes())
    expected = reference["queries"] if "queries" in reference else reference["branches"]
    info = reference["identity"]
    if (
        digest(a.model / "model.safetensors") != info["weights_sha256"]
        or digest(a.model / "config.json") != info["config_sha256"]
    ):
        raise ValueError("Wrong model")
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    tape, _ = prepare(tok, info["tokens"])
    if info["tokens"] > MAX or digest_tape(tape) != info["tape_sha256"]:
        raise ValueError("Input does not match reference")
    start = perf_counter()
    model, tok = load_model(a.model)
    loaded = perf_counter() - start
    proposals = []
    for row in expected:
        q = encode(tok, QUESTIONS[row["question"]])
        t = perf_counter()
        draft = propose(model, tape, row["prefix"], q, len(row["scores"]) - 1)
        proposals.append((q, draft, perf_counter() - t))
    del model
    gc.collect()
    mx.clear_cache()
    t = perf_counter()
    output = head(a.model)
    archive = DenseArchive(a.directory, info, max_tokens=MAX)
    opened = perf_counter() - t
    rows = []
    for (query, draft, seconds), goal in zip(proposals, expected, strict=True):
        r = verify(a.model, output, archive, goal["prefix"], query, draft)
        r.update(
            question=goal["question"],
            draft_s=seconds,
            verification=verify_scores(r["scores"], goal["scores"]),
        )
        rows.append(r)
        print(
            r["prefix"],
            r["question"],
            r["accepted"],
            round(r["verification_s"], 2),
            flush=True,
        )
    return {
        "identity": info,
        "reference_sha256": digest(a.reference),
        "window": BLOCK,
        "load_draft_s": loaded,
        "open_verifier_s": opened,
        "branches": rows,
        "read_bytes": sum(r["read_bytes"] for r in rows),
        "serial_bytes": sum(r["serial_bytes"] for r in rows),
        "accepted": sum(r["accepted"] for r in rows),
        "drafted": sum(len(r["draft"]) for r in rows),
        "warm_total_s": sum(r["draft_s"] + r["verification_s"] for r in rows),
        "passed": all(r["verification"]["first_mismatch"] is None for r in rows),
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


def digest_tape(tape):
    from hashlib import sha256

    return sha256(tape.data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("directory", "reference", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Use a fresh output path")
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    if not result["passed"]:
        raise SystemExit("Mismatch")


if __name__ == "__main__":
    main()
