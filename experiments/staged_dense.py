"""Dense Qwen with one resident decoder layer. Long runs explicitly extrapolate.

For a fixed prompt, substitute layer order for token order without changing the
attention mask. Keep one vector per position between layers. No local eviction.
"""

import argparse
import gc
import json
import shutil
import tempfile
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen2 import ModelArgs, TransformerBlock
from tokenizers import Tokenizer

from check_seek import save_progress
from dense_archive import FORMAT, cache_file
from dense_reference import BLOCK, CONTEXT, digest, identity, measure, prepare, raw
from native import DEFAULT_MODEL, LAYERS

MAX = 8 * CONTEXT
HIDDEN = 1536
TILE = 4096
CHECKPOINT = 7


def decoder(path, i):
    """Load only the chosen layer from the same unmodified checkpoint as stock."""
    params = ModelArgs.from_dict(json.loads((path / "config.json").read_bytes()))
    layer = TransformerBlock(params)
    prefix = f"model.layers.{i}."
    weights = mx.load(str(path / "model.safetensors"))
    layer.load_weights(
        [(k[len(prefix) :], v) for k, v in weights.items() if k.startswith(prefix)],
        strict=True,
    )
    layer.eval()
    mx.eval(layer.parameters())
    return layer


def head(path):
    params = ModelArgs.from_dict(json.loads((path / "config.json").read_bytes()))
    if not params.tie_word_embeddings:
        raise ValueError("Use tied Qwen embeddings")
    weights = mx.load(str(path / "model.safetensors"))
    embed = nn.Embedding(params.vocab_size, params.hidden_size)
    embed.weight = weights["model.embed_tokens.weight"]
    norm = nn.RMSNorm(params.hidden_size, eps=params.rms_norm_eps)
    norm.weight = weights["model.norm.weight"]
    mx.eval(embed.weight, norm.weight)
    return SimpleNamespace(embed_tokens=embed, norm=norm)


def embed_all(path, ids):
    embedding = head(path).embed_tokens
    chunks = []
    for row in ids.reshape(-1, BLOCK):
        h = embedding(mx.array(row, dtype=mx.int32)[None])
        mx.eval(h)
        chunks.append(h)
    return chunks


def load_rows(path, n):
    rows = []
    with path.open("rb") as f:
        for _ in range(n // BLOCK):
            data = np.fromfile(f, dtype="<u2", count=BLOCK * HIDDEN).reshape(
                1, BLOCK, HIDDEN
            )
            h = mx.array(data).view(mx.bfloat16)
            mx.eval(h)
            rows.append(h)
        if f.read(1):
            raise ValueError("Malformed checkpoint")
    return rows


def save_rows(path, chunks):
    with path.open("xb") as stream:
        for h in chunks:
            raw(h).tofile(stream)
    return digest(path)


def save_tensor(path, tensor, prefix):
    """Write one head at a time and hash the native prefix without copying the layer."""
    check = sha256()
    with path.open("wb") as f:
        for h in range(tensor.shape[1]):
            for j in range(0, tensor.shape[2], TILE):
                buf = raw(tensor[:, h : h + 1, j : j + TILE, :]).tobytes()
                if j < prefix:
                    check.update(buf)
                f.write(buf)
    return digest(path), check.hexdigest()


class HiddenRows:
    """Spill the leading rows to a scratch file, replacing each only after use."""

    def __init__(self, chunks, spill, scratch):
        if not 0 <= spill <= len(chunks):
            raise ValueError("Invalid spill size")
        self.chunks = chunks
        self.spill = spill
        self.scratch = scratch
        for i in range(spill):
            self[i] = chunks[i]
            chunks[i] = None

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        if i >= self.spill:
            return self.chunks[i]
        self.scratch.seek(i * BLOCK * HIDDEN * 2)
        a = np.fromfile(self.scratch, dtype="<u2", count=BLOCK * HIDDEN)
        return mx.array(a.reshape(1, BLOCK, HIDDEN)).view(mx.bfloat16)

    def __setitem__(self, i, h):
        if not 0 <= i < len(self) or h.shape != (1, BLOCK, HIDDEN):
            raise ValueError("Unexpected hidden row")
        if i >= self.spill:
            self.chunks[i] = h
        else:
            self.scratch.seek(i * BLOCK * HIDDEN * 2)
            raw(h).tofile(self.scratch)


def process_layer(path, i, chunks, root, expected):
    start = perf_counter()
    n = len(chunks) * BLOCK
    layer = decoder(path, i)
    cache = KVCache()
    cache.keys = mx.zeros((1, 2, n, 128), dtype=mx.bfloat16)
    cache.values = mx.zeros_like(cache.keys)
    mx.eval(cache.keys, cache.values)
    for j in range(len(chunks)):
        x = chunks[j]
        mask = create_attention_mask(x, cache)
        result = layer(x, mask=mask, cache=cache)
        mx.eval(result, cache.keys, cache.values)
        chunks[j] = result
        del result, x
        if (j + 1) % 256 == 0:
            print(
                "layer",
                i + 1,
                "tokens",
                cache.offset,
                "seconds",
                round(perf_counter() - start, 2),
                flush=True,
            )
    if cache.offset != n:
        raise ValueError("Incomplete dense layer")
    checks = []
    for key, value, goal in zip(
        ("k", "v"), cache.keys_and_values(), expected, strict=True
    ):
        full, part = save_tensor(cache_file(root, i, key), value, CONTEXT)
        if part != goal:
            raise ValueError(f"Stock prefix mismatch in layer {i}, {key}")
        checks.append(full)
    return {
        "kv_sha256": checks,
        "native_prefix_verified": True,
        "seconds": perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


def initialize(root, info, reference_sha256, resume):
    initial = {"identity": info, "reference_sha256": reference_sha256}
    if root.exists():
        if not resume:
            raise FileExistsError(root)
        state = json.loads((root / "stage.json").read_bytes())
        if any(state[k] != v for k, v in initial.items()):
            raise ValueError(
                "Checkpoint does not match the model, runtime or token sequence"
            )
        completed = len(state["layers"])
        if completed not in range(0, LAYERS + 1, CHECKPOINT):
            raise ValueError("Invalid checkpoint position")
        for i, r in enumerate(state["layers"]):
            for key, check in zip(("k", "v"), r["kv_sha256"], strict=True):
                if digest(cache_file(root, i, key)) != check:
                    raise ValueError("Checkpoint cache checksum mismatch")
        if (
            completed
            and digest(root / f"stage-{completed}.bf16") != state["hidden_sha256"]
        ):
            raise ValueError("Corrupt hidden checkpoint")
    else:
        root.mkdir(mode=0o700)
        state = {**initial, "layers": []}
        save_progress(root / "stage.json", state)
    return state


def checkpoint(root, state, chunks):
    depth = len(state["layers"])
    temp = root / "intermediate.bf16"
    if temp.exists():
        temp.unlink()
    state["hidden_sha256"] = save_rows(temp, chunks)
    temp.replace(root / f"stage-{depth}.bf16")
    save_progress(root / "stage.json", state)
    if depth > CHECKPOINT:
        (root / f"stage-{depth - CHECKPOINT}.bf16").unlink(missing_ok=True)


def run(args):
    mx.set_cache_limit(8 << 20)
    reference = json.loads(args.native.read_bytes())
    stock = reference["identity"]
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tape, ids = prepare(tok, args.tokens)
    info = identity(args.model, tape, ids)
    if (
        stock["tokens"] != CONTEXT
        or sha256(ids[:CONTEXT].tobytes()).hexdigest() != stock["input_sha256"]
        or any(
            info[k] != stock[k]
            for k in ("weights_sha256", "config_sha256", "block", "mlx", "mlx_lm")
        )
    ):
        raise ValueError("Use the same stock 131072 reference, input and runtime")
    root = args.directory
    state = initialize(root, info, digest(args.native), args.resume)
    completed = len(state["layers"])
    need = (
        (LAYERS - completed) * len(ids) * 1024 + len(ids) * HIDDEN * 4 + 2_000_000_000
    )
    need += args.spill * HIDDEN * 2
    if shutil.disk_usage(root).free < need:
        raise OSError("Not enough disk for dense files and checkpoints")
    start = perf_counter()
    chunks = (
        load_rows(root / f"stage-{completed}.bf16", len(ids))
        if completed
        else embed_all(args.model, ids)
    )
    with tempfile.TemporaryFile(dir=root) as scratch:
        rows = HiddenRows(chunks, args.spill // BLOCK, scratch)
        return finish(args, rows, state, reference, start)


def finish(args, chunks, state, reference, start):
    info = state["identity"]
    completed = len(state["layers"])
    root = args.directory
    if args.spill:
        state["scratch_bytes"] = args.spill * HIDDEN * 2
    for i in range(completed, LAYERS):
        gc.collect()
        mx.clear_cache()
        result = process_layer(
            args.model, i, chunks, root, reference["layer_sha256"][i]
        )
        state["layers"].append(result)
        print(
            "complete",
            i + 1,
            round(result["seconds"], 2),
            "peak MLX",
            result["peak_mlx_bytes"],
            flush=True,
        )
        if (i + 1) % CHECKPOINT == 0 and args.resume:
            checkpoint(root, state, chunks)
    output = head(args.model)
    probes = {}
    checked = 0
    for j, x in enumerate(chunks):
        n = (j + 1) * BLOCK
        if n <= CONTEXT or n % CONTEXT == 0:
            block = measure(output, output.norm(x))
            if n <= CONTEXT:
                if block != reference["blocks"][j]:
                    raise ValueError(f"Native block mismatch at {n}")
                checked += 1
            if n % CONTEXT == 0:
                probes[str(n)] = block
    manifest = {
        "format": FORMAT,
        "identity": info,
        "layer_sha256": [r["kv_sha256"] for r in state["layers"]],
    }
    save_progress(root / "manifest.json", manifest)
    return {
        **state,
        "resumed_layers": completed,
        "native_blocks_exact": checked,
        "extrapolated": args.tokens > CONTEXT,
        "suffix_blocks": probes,
        "kv_file_bytes": sum(
            cache_file(root, i, k).stat().st_size
            for i in range(LAYERS)
            for k in ("k", "v")
        ),
        "checkpoint_bytes": sum(p.stat().st_size for p in root.glob("stage-*.bf16")),
        "peak_mlx_bytes": mx.get_peak_memory(),
        "last_process_s": perf_counter() - start,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("directory", "native", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--tokens", type=int, default=CONTEXT)
    p.add_argument(
        "--extrapolate",
        action="store_true",
        help="Allow positions beyond stock Qwen range",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Write or resume checked intermediate tensors every seven layers",
    )
    p.add_argument(
        "--spill",
        type=int,
        default=0,
        help="How many tokens of hidden states to keep on disk during staging",
    )
    a = p.parse_args()
    if not 0 <= a.spill <= a.tokens or a.spill % BLOCK:
        p.error("Spill must be a multiple of 512 up to the selected length")
    if (
        not CONTEXT <= a.tokens <= MAX
        or a.tokens % CONTEXT
        or (a.tokens > CONTEXT and not a.extrapolate)
    ):
        p.error(
            "Use a multiple of 131072 up to 1048576. Longer runs require --extrapolate."
        )
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Choose a new report path")
    result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
