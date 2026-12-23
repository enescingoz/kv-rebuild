"""Compare the repo's local Qwen stream with stock MLX-LM on identical prefixes.

Only counts, configuration and checksums are saved.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import KVCache

from check_seek import (
    STEP,
    N,
    State,
    build_and_check,
    carry,
    different,
    load_model,
    seek,
    step,
)
from native import BYTES_PER_POSITION

LENGTH = 8192


def mismatch(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == mx.bfloat16
    return mx.sum(a.view(mx.uint16) != b.view(mx.uint16))


def run():
    mx.set_cache_limit(64 << 20)
    model, tok = load_model()
    tape, data = build_and_check(tok, "python", N)
    original = json.loads(
        (Path(__file__).resolve().parents[1] / "runs" / "continuous.json").read_text()
    )
    assert data == next(s for s in original["storage"] if s["source"] == "python")
    print("Verified archive", data, flush=True)
    prefix = tape.read(0, LENGTH).reshape(-1, STEP)
    targets = tape.read(1, LENGTH + 1).reshape(-1, STEP)
    cache = [KVCache() for layer in model.layers]
    state = State()
    rows = []
    for i, x in enumerate(prefix):
        start = i * STEP
        end = start + STEP
        stock = model(mx.array(x, dtype=mx.int32)[None], cache=cache)
        local, full = step(model, state, x)
        assert all(c.offset == end for c in cache)
        state = carry(full)
        # MLX-LM stores rotated K and unrotated V. Apply identical stock
        # positions to the new local K for this comparison only.
        ds = []
        for layer, c, (k, v) in zip(model.layers, cache, full.kv, strict=True):
            comparable_key = layer.self_attn.rope(k[:, :, -STEP:], offset=start)
            ds.append(mismatch(comparable_key, c.keys[:, :, start:end]))
            ds.append(mismatch(v[:, :, -STEP:], c.values[:, :, start:end]))
        ds.append(mismatch(local, stock))

        def greedy(h):
            scores = model.embed_tokens.as_linear(h)
            return mx.argmax(scores, axis=-1)

        # Each model sees identical true input prefixes. The next ID is
        # only used for scoring, never as input to the current prediction.
        expected = mx.array(targets[i], dtype=mx.int32)[None]
        local_top = greedy(local)
        dense_top = greedy(stock)
        diffs = local_top != dense_top
        local_correct = mx.sum(local_top == expected)
        dense_correct = mx.sum(dense_top == expected)
        both_correct = mx.sum((local_top == expected) & (dense_top == expected))
        finite = mx.all(mx.isfinite(local)) & mx.all(mx.isfinite(stock))
        mx.eval(ds, diffs, finite, local_correct, dense_correct, both_correct)
        assert finite.item()
        counts = [int(t.item()) for t in ds]
        row = {
            "block": i,
            "end": end,
            "keys_unequal": sum(counts[:-1:2]),
            "values_unequal": sum(counts[1:-1:2]),
            "hidden_unequal": counts[-1],
            "next_token_disagreements": int(mx.sum(diffs).item()),
        }
        row.update(
            local_next_correct=int(local_correct.item()),
            dense_next_correct=int(dense_correct.item()),
            both_next_correct=int(both_correct.item()),
        )
        if i in (0, 1, 31, 63, len(prefix) - 1):
            err = different(seek(model, tape, i), (local, full))
            row["seek_vs_local_unequal"] = sum(err)
            print(row, flush=True)
        rows.append(row)
    keys = (
        "keys_unequal",
        "values_unequal",
        "hidden_unequal",
        "next_token_disagreements",
    )
    totals = {
        k: sum(row[k] for row in rows)
        for k in keys
        + ("local_next_correct", "dense_next_correct", "both_next_correct")
    }
    result = {
        "tokens": LENGTH,
        "archive": data,
        "block_size": STEP,
        "mlx": mx.__version__,
        "mlx_lm": version("mlx-lm"),
        "dense_logical_kv_bytes": LENGTH * BYTES_PER_POSITION,
        "kv_elements": LENGTH * BYTES_PER_POSITION // 2,
        "totals": totals,
        "layers": len(model.layers),
        "rows": rows,
    }
    print(totals, flush=True)
    assert all(rows[0][k] == 0 for k in keys)
    assert all(r.get("seek_vs_local_unequal", 0) == 0 for r in rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    result = run()
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
