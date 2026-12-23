"""Layer-major replay with singleton projections and batched attention."""

import argparse
import json
import random
from functools import partial
from numbers import Integral
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from check_seek import SEED, N, build_and_check, different
from cone import seek
from native import DEFAULT_MODEL, LAYERS, SINK, State, forward, load_model
from pages import STEP, TAIL


def _join(project, z, sink):
    """Project one block per call to preserve the original BF16 kernel shape."""
    n = len(z) - 1
    rows = mx.concatenate([project(a) for a in z])
    rows = rows.reshape(n + 1, STEP, 2, 128).transpose(0, 2, 1, 3)
    fixed = mx.broadcast_to(sink, (n, 2, SINK, 128))
    return mx.concatenate([fixed, rows[:-1, :, -TAIL:], rows[1:]], axis=2)


def wavefront(model, tape, block):
    """Return the hidden and KV tensors of one complete block in the local model."""
    if isinstance(block, bool) or not isinstance(block, Integral):
        raise TypeError("Expected an integer block")
    block = int(block)
    if not 0 <= block < tape.size // STEP:
        raise IndexError("Seek requires a complete block")
    if block <= LAYERS:
        return seek(model, tape, block)

    _, first = forward(model, State(), tape.read(0, STEP))
    anchors = first.gather(np.arange(SINK))
    mx.async_eval(anchors.kv)
    del first, _
    ids = tape.read((block - LAYERS) * STEP, (block + 1) * STEP)
    x = mx.split(
        model.embed_tokens(mx.array(ids.reshape(-1, STEP), dtype=mx.int32)), LAYERS + 1
    )
    target = []
    for layer, (sk, sv) in zip(model.layers, anchors.kv, strict=True):
        attn = layer.self_attn
        n = len(x) - 1
        z = [layer.input_layernorm(a) for a in x]

        k = _join(attn.k_proj, z, sk)
        v = _join(attn.v_proj, z, sv)
        # Save just the requested block. Other rows serve this layer only.
        last = mx.array([n - 1], dtype=mx.int32)
        target.append((mx.take(k, last, 0), mx.take(v, last, 0)))
        # The oldest row contributes only K,V. Drop it from the next layer.
        q = mx.concatenate([attn.q_proj(a) for a in z[1:]])
        q = q.reshape(n, STEP, 12, 128).transpose(0, 2, 1, 3)
        att = mx.fast.scaled_dot_product_attention(
            attn.rope(q, offset=SINK + TAIL),
            attn.rope(k),
            v,
            scale=attn.scale,
            mask="causal",
        )
        chunks = mx.split(att.transpose(0, 2, 1, 3).reshape(n, STEP, -1), n)
        h = [a + attn.o_proj(b) for a, b in zip(x[1:], chunks, strict=True)]
        x = [a + layer.mlp(layer.post_attention_layernorm(a)) for a in h]
        mx.async_eval(x, target[-1])

    hidden = model.norm(x[0])
    state = State(tuple(target), SINK + TAIL + STEP)
    mx.eval(hidden, state.kv)
    return hidden, state


def benchmark(args):
    mx.set_cache_limit(64 << 20)
    model, tok = load_model(args.model)
    tape, storage = build_and_check(tok, args.source, args.tokens)
    rng = random.Random(SEED)
    total = tape.size // STEP
    blocks = [
        LAYERS + 1,
        *rng.sample(range(LAYERS + 2, total - 1), args.sample - 2),
        total - 1,
    ]
    alternative = "async_submit" if args.async_only else "wavefront"
    methods = {
        "reference": seek,
        alternative: partial(seek, async_submit=True) if args.async_only else wavefront,
    }
    for method in methods.values():
        method(model, tape, 173)
    rows = []
    for i, b in enumerate(blocks):
        order = list(methods)[:: 1 if i % 2 == 0 else -1]
        row = {"block": b, "order": order}
        results = {}
        for name in order:
            mx.synchronize()
            mx.reset_peak_memory()
            baseline = mx.get_active_memory()
            start = perf_counter()
            results[name] = methods[name](model, tape, b)
            mx.synchronize()
            row[name] = {
                "seconds": perf_counter() - start,
                "peak_mlx_bytes": mx.get_peak_memory(),
                "extra_mlx_bytes": mx.get_peak_memory() - baseline,
            }
        errors = different(results[alternative], results["reference"])
        hidden, full = results["reference"]
        row.update(
            kv_unequal=sum(errors[:-1]),
            hidden_unequal=errors[-1],
            kv_elements=full.nbytes // 2,
            hidden_elements=hidden.size,
        )
        del results, hidden, full
        rows.append(row)
        print(
            b,
            row["reference"]["seconds"],
            row[alternative]["seconds"],
            sum(errors),
            flush=True,
        )
    return {
        "storage": storage,
        "model": args.model.name,
        "mlx": mx.__version__,
        "contended": args.contended,
        "alternative": alternative,
        "seed": SEED,
        "median_s": {k: median(row[k]["seconds"] for row in rows) for k in methods},
        "median_paired_ratio": median(
            row["reference"]["seconds"] / row[alternative]["seconds"] for row in rows
        ),
        "passed": all(r["kv_unequal"] == r["hidden_unequal"] == 0 for r in rows),
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tokens", type=int, default=N)
    p.add_argument("--source", choices=("noise", "python"), default="python")
    p.add_argument("--sample", type=int, default=12)
    p.add_argument(
        "--async-only",
        action="store_true",
        help="Test asynchronous submission alone, keeping the block order",
    )
    p.add_argument(
        "--contended",
        action="store_true",
        help="Record that another workload shared the GPU",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 65536 <= args.tokens <= N or args.tokens % STEP:
        p.error("Use a multiple of 64 from 65536 to 4194304")
    if not 2 <= args.sample <= args.tokens // STEP - LAYERS - 1 or args.sample % 2:
        p.error("Choose a positive even sample within the available blocks")
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Choose a new file in an existing directory")
    report = benchmark(args)
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    if not report["passed"]:
        raise SystemExit("BF16 comparison failed")
