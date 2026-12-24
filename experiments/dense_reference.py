"""Record full-attention MLX-LM comparisons without storing text, weights or activations."""

import argparse
import json
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache

from check_seek import save_progress, source
from cone import Tape
from experiment import encode
from native import BYTES_PER_POSITION, DEFAULT_MODEL, load_model

BLOCK = 512
CONTEXT = 131072
PROBES = (8192, 32768, 65536, 98304, CONTEXT - BLOCK)
QUESTIONS = (
    "\n# Briefly summarize the most recent function.\n# Answer:",
    "\n# Name the module being imported here.\n# Module:",
    "\n# The next step in this program is",
)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def raw(x):
    if x.dtype != mx.bfloat16:
        raise ValueError("Expected BF16 values")
    return np.asarray(x.view(mx.uint16), dtype="<u2")


def fingerprint(x):
    return sha256(raw(x).tobytes()).hexdigest()


def prepare(tok, n, ids_path=None):
    """Read the requested prefix. Never pad, invent or silently drop missing IDs."""
    if ids_path is None:
        chunks = list(source(tok, "python", n))
    else:
        with ids_path.open("rb") as f:
            if n <= 0 or ids_path.stat().st_size % 4:
                raise ValueError("Use a nonempty little-endian uint32 token stream")
            values = np.fromfile(f, dtype="<u4", count=n)
        if len(values) != n:
            raise ValueError("Token file shorter than requested prefix")
        chunks = [values]
    tape = Tape.build(chunks)
    ids = tape.read(0, n)
    if not np.array_equal(ids, np.concatenate(chunks)):
        raise ValueError("Token verification failed")
    return tape, ids


def identity(path, tape, ids):
    return {
        "tokens": int(ids.size),
        "input_sha256": sha256(ids.tobytes()).hexdigest(),
        "tape_sha256": sha256(tape.data).hexdigest(),
        "tape_bytes": len(tape.data),
        "weights_sha256": digest(path / "model.safetensors"),
        "config_sha256": digest(path / "config.json"),
        "mlx": mx.__version__,
        "mlx_lm": version("mlx-lm"),
        "block": BLOCK,
        "qwen_context": CONTEXT,
        "kv_bytes": int(ids.size) * BYTES_PER_POSITION,
    }


def measure(model, h):
    logits = model.embed_tokens.as_linear(h[:, -1:, :])
    mx.eval(logits)
    if not mx.all(mx.isfinite(logits)).item():
        raise ValueError("Non-finite next-token logits")
    return {
        "hidden_sha256": fingerprint(h),
        "hidden_elements": h.size,
        "logits_sha256": fingerprint(logits),
        "logits_elements": logits.size,
        "token": int(mx.argmax(logits, axis=-1).item()),
    }


def probe_sizes(n):
    return sorted({x for x in PROBES if x + BLOCK <= n} | {n - BLOCK})


def reference(model, tok, ids, steps, record):
    """One conventional cache. Trim only the temporary suffix after each fork."""
    cache = [KVCache() for _ in model.layers]
    checkpoints = probe_sizes(len(ids))
    blocks = []
    branches = []
    for i, chunk in enumerate(ids.reshape(-1, BLOCK), 1):
        end = i * BLOCK
        hidden = model(mx.array(chunk, dtype=mx.int32)[None], cache=cache)
        mx.eval(hidden, [c.state for c in cache])
        blocks.append(measure(model, hidden))
        if end in checkpoints:
            for j, question in enumerate(QUESTIONS):
                query = encode(tok, question)
                if len(query) + steps > BLOCK:
                    raise ValueError("Probe exceeds the reserved suffix")
                scores = []
                start = perf_counter()
                for k in range(steps):
                    row = query if k == 0 else [scores[-1]["token"]]
                    x = model(mx.array(row, dtype=mx.int32)[None], cache=cache)
                    scores.append(measure(model, x))
                branches.append(
                    {
                        "prefix": end,
                        "question": j,
                        "input_tokens": len(query),
                        "seconds": perf_counter() - start,
                        "scores": scores,
                    }
                )
                for c in cache:
                    c.trim(c.offset - end)
                    if c.offset != end:
                        raise RuntimeError("Failed to restore reference length")
        if i % 16 == 0 or end == len(ids):
            record(end, blocks, branches)
    # Copy only one layer at a time to the host for bitwise verification.
    signatures = []
    for c in cache:
        if c.offset != len(ids):
            raise ValueError("Bad reference cache length")
        signatures.append([fingerprint(a) for a in c.keys_and_values()])
    return blocks, branches, signatures


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tokens", type=int, default=CONTEXT)
    p.add_argument(
        "--ids",
        type=Path,
        help="Use the first --tokens IDs of a private uint32 little-endian file",
    )
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if (
        not 2 * BLOCK <= a.tokens <= CONTEXT
        or a.tokens % BLOCK
        or not 1 <= a.steps <= 64
    ):
        p.error(
            "Use complete 512-token blocks, 1024 through 131072 tokens and 1 to 64 steps"
        )
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Choose an unused output path in an existing directory")
    return a


def main():
    args = parse_args()
    mx.set_cache_limit(48 << 20)
    model, tok = load_model(args.model)
    if model.args.max_position_embeddings != CONTEXT:
        raise ValueError("Wrong native context")
    tape, ids = prepare(tok, args.tokens, args.ids)
    identity_fields = identity(args.model, tape, ids)
    report = {
        "identity": identity_fields,
        "steps": args.steps,
        "method": "stock_mlx_lm",
    }
    started = perf_counter()
    progress = args.out.with_suffix(".progress.json")

    def record(end, blocks, branches):
        save_progress(
            progress,
            {
                "identity": identity_fields,
                "processed": end,
                "elapsed_s": perf_counter() - started,
                "branches": len(branches),
            },
        )
        print(
            end,
            len(branches),
            round(perf_counter() - started, 2),
            mx.get_peak_memory(),
            flush=True,
        )

    blocks, branches, signatures = reference(model, tok, ids, args.steps, record)
    report.update(
        blocks=blocks,
        branches=branches,
        layer_sha256=signatures,
        elapsed_s=perf_counter() - started,
        peak_mlx_bytes=mx.get_peak_memory(),
    )
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    progress.unlink()


if __name__ == "__main__":
    main()
