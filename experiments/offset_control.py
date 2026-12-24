"""Hold block text fixed and move only RoPE positions. No prior K/V in these controls."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from tokenizers import Tokenizer

from check_seek import N, save_progress
from dense_reference import BLOCK, CONTEXT, digest, identity, prepare
from full_reference import settings
from native import DEFAULT_MODEL, LAYERS
from reference_quality import BIN, score_tile
from staged_dense import decoder, head


@dataclass(frozen=True)
class OffsetOnly:
    """The stock attention layer uses offset for RoPE. Return only this block's K/V."""

    offset: int

    def update_and_fetch(self, keys, values):
        if self.offset < 0 or keys.shape != values.shape or keys.shape[2] != BLOCK:
            raise ValueError("Expected one isolated block")
        return keys, values


def sample(report):
    n = report["identity"]["tokens"]
    rows = report["scores"]
    if (
        n != 2 * CONTEXT
        or report["head_device"] != "cpu"
        or [r["offset"] for r in rows] != list(range(0, n, BLOCK))
        or any(not 0 <= r["within_block"] < BLOCK for r in rows)
    ):
        raise ValueError("Use the complete CPU score file")
    # Last block of each non-overlapping bin. Keep exactly the 511 targets inside it.
    return rows[BIN // BLOCK - 1 :: BIN // BLOCK]


def isolated(path, output, ids, blocks):
    offsets = (0, None, N - BLOCK)
    inputs = []
    for row in blocks:
        start = row["offset"]
        tokens = ids[start : start + BLOCK]
        embed = output.embed_tokens(mx.array(tokens, dtype=mx.int32)[None])
        mx.eval(embed)
        inputs.extend((tokens, start if pos is None else pos, embed) for pos in offsets)
    for i in range(LAYERS):
        layer = decoder(path, i)
        for j, (tokens, pos, x) in enumerate(inputs):
            y = layer(x, mask=create_attention_mask(x), cache=OffsetOnly(pos))
            mx.eval(y)
            inputs[j] = tokens, pos, y
        del layer
    results = []
    for tokens, pos, x in inputs:
        h = output.norm(x)
        mx.eval(h)
        hits, losses = [], []
        for j in range(0, BLOCK, 128):
            logits = output.embed_tokens.as_linear(h[:, j : j + 128])[0]
            hit, loss = score_tile(logits, tokens[j + 1 : j + 129])
            hits.extend(hit.tolist())
            losses.extend(loss.tolist())
            del logits
        if len(hits) != BLOCK - 1 or not math.isfinite(sum(losses)):
            raise ValueError("Invalid block predictions")
        results.append({"position": pos, "correct": sum(hits), "nll_sum": sum(losses)})
    return [
        {
            "offset": b["offset"],
            "historical": b["within_block"],
            "alone": results[3 * j : 3 * j + 3],
        }
        for j, b in enumerate(blocks)
    ]


def run(a):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(16 << 20)
    start = perf_counter()
    report = json.loads(a.scores.read_bytes())
    blocks = sample(report)
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    tape, ids = prepare(tok, 2 * CONTEXT, a.ids)
    info = identity(a.model, tape, ids)
    if (
        report["identity"] != info
        or report["scorer_sha256"]
        != digest(Path(__file__).with_name("reference_quality.py"))
        or not a.extrapolate
    ):
        raise ValueError(
            "Use matching weights, tape and scorer with explicit extrapolation"
        )
    inputs = {
        "identity": info,
        "context": settings(a.model),
        "scores_sha256": digest(a.scores),
        "script": digest(Path(__file__)),
    }
    state = {"inputs": inputs, "rows": [], "seconds": 0.0}
    if a.progress.exists():
        state = json.loads(a.progress.read_bytes())
        previous = state["rows"]
        if (
            state["inputs"] != inputs
            or len(previous) > len(blocks)
            or any(
                r["offset"] != blocks[i]["offset"]
                or r["historical"] != blocks[i]["within_block"]
                or [z["position"] for z in r["alone"]] != [0, r["offset"], N - BLOCK]
                for i, r in enumerate(previous)
            )
        ):
            raise ValueError("Offset checkpoint mismatch")
    output = head(a.model)
    elapsed = state["seconds"]
    for i in range(len(state["rows"]), len(blocks), 4):
        state["rows"].extend(isolated(a.model, output, ids, blocks[i : i + 4]))
        state["seconds"] = elapsed + perf_counter() - start
        save_progress(a.progress, state)
        print(len(state["rows"]), round(state["seconds"], 2), flush=True)
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "progress", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--extrapolate", action="store_true")
    p.add_argument("--ids", type=Path)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = p.parse_args()
    if a.out.exists() or a.progress.resolve() == a.out.resolve():
        p.error("Use a new output file separate from the progress file")
    report = run(a)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
