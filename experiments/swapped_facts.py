"""Counterfactual digit lookups across an artificial rotary-position gap.

All questions are identical across two distinct assignments and an omission.
Only 4096 historical keys are visible. The position gap contains no tokens.
"""

import argparse
import json
import random
import string
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache
from tokenizers import Tokenizer

from check_seek import N, save_progress
from dense_reference import BLOCK, digest, fingerprint
from experiment import encode
from full_reference import pass_rows, settings, tensor_signature
from gap_bands import BANDS
from native import DEFAULT_MODEL, LAYERS
from staged_dense import decoder, head

SIZE = 4096
SEED = 60241
FAR = N - BLOCK
ARMS = ("adjacent", "distant", "fast", "slow", "all")
COUNT = 10


def code_hash(ids):
    return sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()


def make_fixture(tok, seed=SEED):
    rng = random.Random(seed)
    labels = list(range(COUNT))
    digits = [encode(tok, str(i))[0] for i in labels]
    if (
        any(encode(tok, str(i)) != [v] for i, v in enumerate(digits))
        or len(set(digits)) != COUNT
    ):
        raise ValueError("Expected single-token digits")
    order = rng.sample(labels, COUNT)
    a = rng.sample(labels, COUNT)
    while True:
        b = rng.sample(labels, COUNT)
        if all(x != y for x, y in zip(a, b, strict=True)):
            break
    instruction = "# Repeat the earlier assignment exactly.\n"
    keys = []
    for _ in range(5000):
        key = "ref_" + "".join(rng.choices(string.ascii_lowercase, k=5)) + " = "
        if key in keys or len(encode(tok, key)) != 7:
            continue
        if encode(tok, instruction + key) != encode(tok, instruction) + encode(
            tok, key
        ):
            continue
        if all(
            encode(tok, key + str(i) + "\n")
            == encode(tok, key) + [digits[i]] + encode(tok, "\n")
            for i in labels
        ):
            keys.append(key)
        if len(keys) == 2 * COUNT:
            break
    if len(keys) != 2 * COUNT:
        raise ValueError("Could not create equal-width identifiers")
    lines = []
    locations = [None] * COUNT
    tokens = 0

    # Random comments keep the assignment locations fixed for every condition.
    def fill(end):
        nonlocal tokens
        while end - tokens >= 32:
            line = "# note " + "".join(rng.choices(string.ascii_lowercase, k=21)) + "\n"
            lines.append(line)
            tokens += len(encode(tok, line))
        if (end - tokens) % 2:
            lines.append("# note\n")
            tokens += 3
        while tokens < end:
            lines.append("pass\n")
            tokens += 2
        if tokens != end:
            raise ValueError("Filler overshoot")

    for j, i in enumerate(order):
        fill((j + 1) * 272)
        locations[i] = tokens + 7
        lines.append(i)
        tokens += 9
    fill(SIZE)

    def history(values, skip):
        text = "".join(
            s if isinstance(s, str) else keys[s + skip] + str(values[s]) + "\n"
            for s in lines
        )
        ids = encode(tok, text)
        if len(ids) != SIZE or any(
            ids[p] != digits[values[i]] for i, p in enumerate(locations)
        ):
            raise ValueError("Retokenization changed the assignment boundaries")
        return ids

    histories = [history(a, 0), history(b, 0), history(a, COUNT)]
    if [i for i in range(SIZE) if histories[0][i] != histories[1][i]] != sorted(
        locations
    ):
        raise ValueError("Only digit positions may change")
    questions = [encode(tok, instruction + k) for k in keys[:COUNT]]
    for k in keys[:COUNT]:
        name = k.split()[0]
        if [tok.decode(row).count(name) for row in histories] != [1, 1, 0]:
            raise ValueError("Unexpected identifier occurrence")
    return (
        histories,
        questions,
        {
            "seed": seed,
            "positions": locations,
            "labels": [a, b],
            "digits": digits,
            "question_hashes": [code_hash(q) for q in questions],
            "history_hashes": [code_hash(r) for r in histories],
        },
    )


class Rotation:
    def __init__(self, rope, arm, far):
        self.rope = rope
        self.arm = arm
        self.far = far
        lo, hi = BANDS.get(arm, (0, 0))
        self.mask = mx.array([lo <= i < hi for i in range(64)] * 2)

    def __call__(self, x, *, offset):
        if offset != SIZE:
            raise ValueError("Invalid branch start")
        if self.arm == "adjacent":
            return self.rope(x, offset=offset)
        remote = self.rope(x, offset=self.far)
        if self.arm == "distant":
            return remote
        return mx.where(self.mask, self.rope(x, offset=offset), remote)


def layer_pass(block, history, branches, far):
    cache = KVCache()
    pass_rows(block, cache, history)

    def signatures():
        if cache.offset != SIZE:
            raise ValueError("Changed history length")
        return [tensor_signature(t, SIZE) for t in (cache.keys, cache.values)]

    before = signatures()
    original = block.self_attn.rope
    try:
        for arm, batch in branches.items():
            block.self_attn.rope = Rotation(original, arm, far)
            for j, x in enumerate(batch):
                row = [x]
                pass_rows(block, cache, row)
                if cache.trim(x.shape[1]) != x.shape[1] or cache.offset != SIZE:
                    raise ValueError("Branch leaked")
                batch[j] = row[0]
    finally:
        block.self_attn.rope = original
    if before != signatures():
        raise ValueError("Changed historical KV")
    return before


def decode(out, hidden, digits):
    h = out.norm(hidden)
    scores = out.embed_tokens.as_linear(h[:, -1:, :])
    mx.eval(scores)
    logits = np.asarray(scores.astype(mx.float32)).reshape(-1)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    return {
        "hidden": fingerprint(h),
        "scores": fingerprint(scores),
        "top": int(logits.argmax()),
        "digit_logits": logits[digits].tolist(),
    }


def summarize(rows, fixture):
    a, b = fixture["labels"]
    digits = fixture["digits"]
    result = {}
    for arm in ARMS:
        first, second, omitted = [row[arm] for row in rows]
        totals = []
        restricted = []
        reversal = []
        margins = []
        hits = 0
        for j, (x, y) in enumerate(zip(a, b, strict=True)):
            one, two = first[j], second[j]
            totals.append([one["top"] == digits[x], two["top"] == digits[y]])
            margins.append(
                [
                    one["digit_logits"][x] - one["digit_logits"][y],
                    two["digit_logits"][y] - two["digit_logits"][x],
                ]
            )
            reversal.append(min(margins[-1]) > 0)
            for row, val in ((one, x), (two, y)):
                scores = row["digit_logits"]
                restricted.append(
                    scores[val] > max(z for k, z in enumerate(scores) if k != val)
                )
            hits += int(omitted[j]["top"] in (digits[x], digits[y]))
        result[arm] = {
            "correct": sum(map(sum, totals)),
            "both": sum(map(all, totals)),
            "digit_only": sum(restricted),
            "margin_reversals": sum(reversal),
            "mean_margin": mean(map(mean, margins)),
            "omission_hits_either": hits,
        }
    if any(r["adjacent"] != r["all"] for r in rows):
        raise ValueError("All-pair reset does not reproduce the adjacent control")
    return result


def run(a):
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    if (
        not mx.metal.is_available()
        or mx.default_device() != mx.gpu
        or not SIZE < a.far <= FAR
    ):
        raise ValueError("Expected MLX Metal and a positive gap")
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    histories, questions, fixture = make_fixture(tok, a.seed)
    print("frozen", fixture["history_hashes"], flush=True)
    out = head(a.model)
    prompts = [out.embed_tokens(mx.array(q, dtype=mx.int32)[None]) for q in questions]
    branches = [{k: prompts.copy() for k in ARMS} for _ in histories]
    chunks = [
        [
            out.embed_tokens(mx.array(row, dtype=mx.int32)[None])
            for row in np.array(seq).reshape(-1, BLOCK)
        ]
        for seq in histories
    ]
    mx.eval(prompts, chunks)
    hashes = []
    for j in range(LAYERS):
        block = decoder(a.model, j)
        hashes.append(
            [
                layer_pass(block, x, b, a.far)
                for x, b in zip(chunks, branches, strict=True)
            ]
        )
        del block
        if not (j + 1) % 7:
            print(j + 1, round(perf_counter() - start, 2), flush=True)
    rows = [
        {
            arm: [decode(out, x, fixture["digits"]) for x in states]
            for arm, states in b.items()
        }
        for b in branches
    ]
    return {
        "script": digest(Path(__file__)),
        "inputs": {
            k: digest(a.model / k)
            for k in ("tokenizer.json", "model.safetensors", "config.json")
        },
        "context": settings(a.model),
        "physical_history": SIZE,
        "far": a.far,
        "fixture": fixture,
        "width": len(questions[0]),
        "checked_layers": len(hashes),
        "cache_hash": sha256(json.dumps(hashes).encode()).hexdigest(),
        "summary": summarize(rows, fixture),
        "rows": rows,
        "elapsed_s": perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--far", type=int, default=FAR)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--extrapolate", action="store_true", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Use a fresh output")
    result = run(a)
    save_progress(a.out, result)
    print(result["summary"])
