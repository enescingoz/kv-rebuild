"""Probe only Qwen's first layer at long lengths, including extrapolated positions.

The full-width control projects every prefix token. The dictionary variant only
projects distinct token IDs and materializes one grouped-query KV head at a time.
Both evaluate suffix rows with exact dense attention over the prefix.
"""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from check_seek import N
from dense_reference import BLOCK, CONTEXT, digest, fingerprint, identity, prepare, raw
from native import DEFAULT_MODEL, load_model

SIZES = (8192, CONTEXT, 524288, 1048576, 2097152, N)
WIDTHS = (1, 64)
TILE = 8192


def projected(model, tokens):
    layer = model.layers[0]
    attn = layer.self_attn
    z = layer.input_layernorm(
        model.embed_tokens(mx.array(tokens, dtype=mx.int32)[None])
    )
    return (
        attn.k_proj(z).reshape(1, -1, 2, 128).transpose(0, 2, 1, 3),
        attn.v_proj(z).reshape(1, -1, 2, 128).transpose(0, 2, 1, 3),
    )


def dictionary(model, ids, aligned):
    unique, inverse = np.unique(ids, return_inverse=True)
    # Pad the projection batch to preserve the BF16 prefill kernel.
    tokens = np.pad(unique, (0, (-len(unique)) % BLOCK))
    if aligned:
        pairs = [projected(model, row) for row in tokens.reshape(-1, BLOCK)]
        k, v = (mx.concatenate(parts, axis=2) for parts in zip(*pairs, strict=True))
    else:
        k, v = projected(model, tokens)
    table = tuple(mx.contiguous(x[0, :, : len(unique)]) for x in (k, v))
    mx.eval(table)
    return table, inverse.astype(np.int32)


def make_kv(model, ids, table, head, tile):
    n = len(ids)
    attn = model.layers[0].self_attn
    heads = 2 if table is None else 1
    keys = mx.zeros((1, heads, n, 128), dtype=mx.bfloat16)
    values = mx.zeros_like(keys)
    mx.eval(keys, values)
    for i in range(0, n, tile):
        section = ids[i : i + tile]
        if table is None:
            k, v = projected(model, section)
        else:
            indices = mx.array(section, dtype=mx.int32)
            k, v = (mx.take(w[head], indices, axis=0)[None, None] for w in table)
        keys[:, :, i : i + len(section), :] = attn.rope(k, offset=i)
        values[:, :, i : i + len(section), :] = v
        mx.eval(keys, values)
    return keys, values


def gather_kv(model, ids, table, head):
    """Build one head directly, avoiding repeated updates to multi-GB buffers."""
    indices = mx.array(ids, dtype=mx.int32)
    keys = mx.take(table[0][head], indices, axis=0)[None, None]
    keys = model.layers[0].self_attn.rope(keys, offset=0)
    mx.eval(keys)
    values = mx.take(table[1][head], indices, axis=0)[None, None]
    mx.eval(values)
    return keys, values


def hash_head(check, x):
    # Hash contiguous slices in canonical batch, KV head, position, channel order.
    for i in range(0, x.shape[2], 65536):
        a = raw(x[:, :, i : i + 65536])
        check.update(a.tobytes())


class FullPrefix:
    """Stock layer callback with preprojected historical KV, including suffix rows."""

    def __init__(self, k, v, width):
        self.k, self.v = k, v
        self.offset = k.shape[2] - width

    def update_and_fetch(self, k, v):
        # A one-row projection can differ from a prefill projection. Only use
        # the attached values for a comparison to the prefilled history.
        self.same = all(
            mx.array_equal(a[:, :, self.offset :], b).item()
            for a, b in ((self.k, k), (self.v, v))
        )
        return self.k, self.v


def forward_suffix(model, ids, k, v, results, head, widths):
    layer = model.layers[0]
    attn = layer.self_attn
    for width in widths:
        mask = "causal" if width > 1 else None
        x = model.embed_tokens(mx.array(ids[-width:], dtype=mx.int32)[None])
        if head is None:
            cache = FullPrefix(k, v, width)
            value = layer(x, mask=mask, cache=cache)
            mx.eval(value)
            results[width] = {
                "hidden": fingerprint(value),
                "elements": value.size,
                "suffix_kv_matches_projected": cache.same,
            }
        else:
            z = layer.input_layernorm(x)
            q = attn.q_proj(z).reshape(1, width, 12, 128).transpose(0, 2, 1, 3)
            q = attn.rope(q[:, 6 * head : 6 * (head + 1)], offset=len(ids) - width)
            o = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=attn.scale, mask=mask
            )
            mx.eval(o)
            if head == 0:
                results[width] = o
            else:
                joined = mx.concatenate([results[width], o], axis=1)
                h = x + attn.o_proj(joined.transpose(0, 2, 1, 3).reshape(1, width, -1))
                y = h + layer.mlp(layer.post_attention_layernorm(h))
                mx.eval(y)
                results[width] = {"hidden": fingerprint(y), "elements": y.size}


def measure(model, ids, mode, control, aligned):
    n = len(ids)
    results = {}
    mx.clear_cache()
    mx.reset_peak_memory()
    begin = perf_counter()
    if mode in ("dictionary", "gather"):
        table, positions = dictionary(model, ids, aligned)
        size = sum(a.nbytes for a in table)
        heads = (0, 1)
    else:
        table, positions = None, ids
        size = 0
        heads = (None,)
    setup = perf_counter() - begin
    checks = [sha256(), sha256()]
    native = [sha256(), sha256()]
    kv_time = attention_time = 0.0
    for head in heads:
        start = perf_counter()
        if mode == "gather":
            k, v = gather_kv(model, positions, table, head)
        else:
            k, v = make_kv(model, positions, table, head, BLOCK if aligned else TILE)
        kv_time += perf_counter() - start
        for j, z in enumerate((k, v)):
            for h in range(z.shape[1]):
                part = z[:, h : h + 1, :, :]
                hash_head(checks[j], part)
                if n >= CONTEXT:
                    hash_head(native[j], part[:, :, :CONTEXT, :])
            del part
        del z
        start = perf_counter()
        forward_suffix(model, ids, k, v, results, head, (BLOCK,) if aligned else WIDTHS)
        attention_time += perf_counter() - start
        del k, v
    return {
        "n": n,
        "outside_native_range": n > CONTEXT,
        "heads_at_once": 2 if table is None else 1,
        "dictionary_bytes": size,
        "dictionary_s": setup,
        "kv_s": kv_time,
        "suffix_s": attention_time,
        "elapsed_s": perf_counter() - begin,
        "native_prefix_kv_exact": None
        if n < CONTEXT
        else [c.hexdigest() for c in native] == control,
        "kv_sha256": [c.hexdigest() for c in checks],
        "peak_mlx_bytes": mx.get_peak_memory(),
        "outputs": {str(w): r for w, r in results.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["full", "dictionary", "gather"])
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--native", type=Path, required=True, help="131072-token stock reference"
    )
    p.add_argument("--control", type=Path, help="Report from full mode")
    p.add_argument("--max-tokens", type=int, choices=SIZES, default=N)
    p.add_argument(
        "--aligned",
        action="store_true",
        help="Use the exact stock 512-row prefill shape throughout",
    )
    a = p.parse_args()
    if (
        (a.mode != "full") != bool(a.control)
        or a.out.exists()
        or not a.out.parent.is_dir()
    ):
        p.error(
            "Supply --control in dictionary or gather mode. Choose a fresh output path."
        )
    mx.set_cache_limit(32 << 20)
    model, tok = load_model(a.model)
    # This experiment never executes the other 27 layers. The process peak
    # nevertheless includes loading the full model from disk at startup.
    del model.layers[1:]
    gc.collect()
    mx.clear_cache()
    tape, ids = prepare(tok, a.max_tokens)
    detail = identity(a.model, tape, ids)
    native = json.loads(a.native.read_bytes())
    if (
        native["identity"]["tokens"] != CONTEXT
        or native["identity"]["weights_sha256"] != detail["weights_sha256"]
        or (
            len(ids) >= CONTEXT
            and sha256(ids[:CONTEXT].tobytes()).hexdigest()
            != native["identity"]["input_sha256"]
        )
    ):
        p.error("Stock reference mismatch")
    rows = []
    for n in SIZES:
        if n > a.max_tokens:
            break
        row = measure(model, ids[:n], a.mode, native["layer_sha256"][0], a.aligned)
        print(
            n,
            round(row["elapsed_s"], 2),
            row["peak_mlx_bytes"],
            row["native_prefix_kv_exact"],
            flush=True,
        )
        rows.append(row)
    report = {
        "mode": a.mode,
        "identity": detail,
        "native_sha256": digest(a.native),
        "layers_tested": 1,
        "rows": rows,
    }
    if a.aligned:
        report["aligned"] = True
    if a.control:
        control = json.loads(a.control.read_bytes())
        if (
            control["mode"] != "full"
            or control["identity"] != detail
            or bool(control.get("aligned")) != a.aligned
        ):
            p.error("First-layer reference mismatch")
        report["control_sha256"] = digest(a.control)
        for r, c in zip(rows, control["rows"], strict=True):
            if r["n"] != c["n"]:
                p.error("Unexpected length")
            r["kv_exact"] = r["kv_sha256"] == c["kv_sha256"]
            r["hidden_exact"] = {
                w: o["hidden"] == c["outputs"][w]["hidden"]
                for w, o in r["outputs"].items()
            }
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
