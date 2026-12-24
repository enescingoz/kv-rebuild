"""Test dependence on an old passage using two equal-size attention ablations.

Use exact 32-token cues from a real, verified 262K prefix. Removing access to
a KV block does not erase indirect effects in historical representations.
"""

import argparse
import keyword
import re
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from check_seek import save_progress
from cone import Tape
from dense_reference import BLOCK, digest, fingerprint
from full_reference import init_cache, pass_rows, tensor_signature
from native import DEFAULT_MODEL, LAYERS
from slow_keys import PREFIX, init_alternate, load, phases
from staged_dense import decoder, head
from streamed_reference import FullWidthBuffer

# Frozen before scoring. One rare identifier-shaped next token per 16K bin.
POSITIONS = (8850, 24509, 40805, 58204, 73408, 89951, 106147, 122952)
WIDTH = 32
MODES = ("full", "without_source", "without_neighbor")


def source_block(i):
    return POSITIONS[i] // BLOCK


def omission(i, mode):
    if mode not in MODES:
        raise ValueError("Unknown condition")
    if mode == "full":
        return None
    own = source_block(i)
    return own if mode == "without_source" else own - 1


def verify_examples(ids, tok):
    if ids.shape != (PREFIX,) or ids.dtype != np.dtype("<u4"):
        raise ValueError("Expected the audited prefix")
    counts = np.bincount(ids.astype(np.int64))
    text = tok.decode(ids.tolist(), skip_special_tokens=False)
    data = ids.tobytes()
    for i, p in enumerate(POSITIONS):
        word = tok.decode([int(ids[p])], skip_special_tokens=False)
        cue = ids[p - WIDTH : p].tolist()
        raw = tok.decode(cue, skip_special_tokens=False)
        after = tok.decode(ids[p + 1 : p + 5].tolist(), skip_special_tokens=False)
        if (
            p // 16384 != i
            or not 64 <= p % BLOCK < 448
            or counts[int(ids[p])] != 1
            or not re.fullmatch(r" ?[A-Za-z_][A-Za-z_0-9]{3,}", word)
            or keyword.iskeyword(word.strip())
            or text.count(word.strip()) != 1
            or re.match(r"\w", after)
            or (not word.startswith(" ") and re.search(r"\w$", raw))
            or tok.encode(raw, add_special_tokens=False).ids != cue
            or data.count(ids[p - 16 : p].tobytes()) != 1
        ):
            raise ValueError(f"Unexpected cue at {p}")
    return [
        {
            "position": p,
            "cue_sha256": sha256(ids[p - WIDTH : p].tobytes()).hexdigest(),
            "source_block": source_block(i),
            "neighbor_block": omission(i, "without_neighbor"),
        }
        for i, p in enumerate(POSITIONS)
    ]


class Withheld:
    def __init__(self, cache, index):
        self.cache = cache
        self.offset = cache.offset
        self.start = index * BLOCK
        if not 0 <= self.start <= self.offset - BLOCK:
            raise ValueError("Missing complete historical block")

    def update_and_fetch(self, k, v):
        def skip(x):
            return mx.concatenate(
                [x[:, :, : self.start], x[:, :, self.start + BLOCK :]], axis=2
            )

        self.keys, self.values = map(skip, self.cache.update_and_fetch(k, v))
        if self.keys.shape[2] != self.offset + k.shape[2] - BLOCK:
            raise ValueError("Wrong visible length")
        return self.keys, self.values


def score(out, x, target):
    h = out.norm(x)
    logits = out.embed_tokens.as_linear(h[:, -1:, :])
    mx.eval(logits)
    z = logits[0, 0].astype(mx.float32)
    logprob = float((z[target] - mx.logsumexp(z)).item())
    if not np.isfinite(logprob):
        raise ValueError("Invalid logits")
    return {
        "correct": int(mx.argmax(z).item()) == target,
        "margin": float(
            (
                z[target]
                - mx.max(mx.where(mx.arange(z.size) == target, -float("inf"), z))
            ).item()
        ),
        "logprob": logprob,
        "rank": int(mx.sum(z > z[target]).item()) + 1,
        "logits_sha256": fingerprint(logits),
    }


def compare(results, metric):
    return results["without_neighbor"][metric] - results["without_source"][metric]


def run(a):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise ValueError("Expected Metal")
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    # No held-out blocks are used by this protocol.
    a.offsets = []
    store, ref, _, _ = load(a)
    tape = Tape((a.directory / "history.qbc").read_bytes())
    ids = tape.read(0, PREFIX)
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    if sha256(ids.tobytes()).hexdigest() != ref["identity"]["input_sha256"]:
        raise ValueError("Input changed")
    plan = verify_examples(ids, tok)
    print("preselected", POSITIONS, flush=True)
    out = head(a.model)
    indices = (a.pair * 2, a.pair * 2 + 1)
    inputs = {
        i: out.embed_tokens(
            mx.array(ids[POSITIONS[i] - WIDTH : POSITIONS[i]], dtype=mx.int32)[None]
        )
        for i in indices
    }
    arms = ("stock", "adjusted")
    states = {(arm, i, m): inputs[i] for arm in arms for i in indices for m in MODES}
    phase = phases(PREFIX)
    mx.eval(list(inputs.values()), phase)
    for j in range(LAYERS):
        block = decoder(a.model, j)
        cache = FullWidthBuffer(
            init_cache(j, PREFIX, PREFIX, store, ref["layer_sha256"])
        )
        for arm in arms:
            active = cache if arm == "stock" else init_alternate(cache, phase)
            for i in indices:
                for mode in MODES:
                    key = arm, i, mode
                    index = omission(i, mode)
                    visible = active if index is None else Withheld(active, index)
                    batch = [states[key]]
                    pass_rows(block, visible, batch)
                    if active.trim(WIDTH) != WIDTH or active.offset != PREFIX:
                        raise ValueError("Suffix contaminated the prefix")
                    states[key] = batch[0]
                    del visible
            del active
        if [tensor_signature(v, PREFIX) for v in (cache.keys, cache.values)] != ref[
            "layer_sha256"
        ][j]:
            raise ValueError("Original KV changed")
        del block, cache
        if not (j + 1) % 7:
            print(j + 1, round(perf_counter() - start, 2), flush=True)
    if (
        store.packed_read != store.packed_bytes
        or store.bytes_read != ref["identity"]["kv_bytes"]
    ):
        raise ValueError("Unexpected archive read volume")
    results = []
    for i in indices:
        item = {"index": i}
        for arm in arms:
            group = {
                m: score(out, states[arm, i, m], int(ids[POSITIONS[i]])) for m in MODES
            }
            item[arm] = {
                **group,
                "logprob_difference": compare(group, "logprob"),
                "margin_difference": compare(group, "margin"),
            }
        results.append(item)
    return {
        "prefix": PREFIX,
        "width": WIDTH,
        "layers": LAYERS,
        "sha256": {k: digest(getattr(a, k)) for k in ("audit", "build", "quality")},
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("passage_use", "slow_keys", "streamed_reference")
        },
        "tokenizer_sha256": digest(a.model / "tokenizer.json"),
        "plan": plan,
        "results": results,
        "packed_bytes_read": store.packed_read,
        "elapsed_s": perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("audit", "build", "quality", "directory", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--pair", type=int, required=True, choices=range(4))
    p.add_argument("--extrapolate", action="store_true", required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Use a fresh output")
    report = run(a)
    save_progress(a.out, report)
    for row in report["results"]:
        print(
            row["index"],
            [
                (k, row[k]["full"]["correct"], round(row[k]["logprob_difference"], 3))
                for k in ("stock", "adjusted")
            ],
        )
