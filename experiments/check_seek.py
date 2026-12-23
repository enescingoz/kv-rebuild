"""Compare exact token recovery and bounded KV reconstruction with independent runs."""

import argparse
import json
import os
import random
import time
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from cone import PAGE, VOCAB, Tape, carry, seek
from experiment import blocks, encode, probes
from native import (
    BYTES_PER_POSITION,
    DEFAULT_MODEL,
    LAYERS,
    SINK,
    State,
    forward,
    load_model,
)
from pages import STEP, TAIL

SEED = 20261223
N = 4194304


def source(tok, kind, n):
    if kind == "template":
        yield from blocks(tok, n, SEED, probes(n, SEED, 5))
    elif kind == "noise":
        rng = np.random.default_rng(SEED)
        for start in range(0, n, PAGE):
            yield rng.integers(0, VOCAB, min(PAGE, n - start), dtype="<u4")
    elif kind == "python":
        root = Path(distribution("transformers").locate_file("transformers"))
        for path in sorted(root.rglob("*.py")):
            ids = encode(tok, path.read_text(encoding="utf-8"))[:n]
            if ids:
                yield ids
                n -= len(ids)
            if not n:
                return
        raise RuntimeError("Insufficient Python source")
    else:
        raise ValueError(kind)


def build_and_check(tok, kind, n):
    tape = Tape.build(source(tok, kind, n))
    if n != tape.size:
        raise RuntimeError("Unexpected input length")
    digest = sha256()
    # Compare every ID in order, not just a hash. Buffer a single decoded
    # page alongside the independent regeneration of the test input.
    start = 0
    for chunk in source(tok, kind, n):
        ids = np.asarray(chunk, dtype="<u4")
        digest.update(ids.tobytes())
        while len(ids):
            if start % PAGE == 0:
                decoded = tape.read(start, min(n, start + PAGE))
            j = start % PAGE
            k = min(len(ids), len(decoded) - j)
            if not np.array_equal(ids[:k], decoded[j : j + k]):
                raise RuntimeError(f"Mismatch near {start}")
            start += k
            ids = ids[k:]
    if start != n:
        raise RuntimeError("Truncated verification")
    return tape, {
        "source": kind,
        "input_sha256": digest.hexdigest(),
        "ids_checked": n,
        "tape_bytes": len(tape.data),
        "tape_plus_logical_kv_bytes": len(tape.data)
        + (STEP + SINK + TAIL) * BYTES_PER_POSITION,
    }


def tensors(result):
    hidden, state = result
    return [x for layer in state.kv for x in layer] + [hidden]


def different(left, right):
    """Compare the raw BF16 bits, including signs of zero."""
    checks = []
    for x, y in zip(tensors(left), tensors(right), strict=True):
        if x.dtype != mx.bfloat16 or y.dtype != x.dtype or x.shape != y.shape:
            raise ValueError("Different tensor representation")
        checks.append(mx.sum(x.view(mx.uint16) != y.view(mx.uint16)))
    mx.eval(checks)
    return [int(x.item()) for x in checks]


def step(model, state, ids):
    result = forward(model, state, ids)
    mx.eval(result[0], result[1].kv)
    return result


def compare(model, tape, index, reference, kind):
    start = time.monotonic()
    actual = seek(model, tape, index)
    seconds = time.monotonic() - start
    errors = different(actual, reference)
    # Negative control sees all opening sinks and the exact previous tail IDs
    # but skips contextualizing the intervening blocks.
    control = carry(step(model, State(), tape.read(0, STEP))[1])
    prev, current = tape.read((index - 1) * STEP, (index + 1) * STEP).reshape(2, STEP)
    control = carry(step(model, control, prev)[1])
    short = different(step(model, control, current), reference)
    if any(errors):
        raise AssertionError((index, errors))
    return {
        "block": index,
        "reference": kind,
        "seconds": round(seconds, 4),
        "kv_bit_mismatches": sum(errors[:-1]),
        "hidden_bit_mismatches": errors[-1],
        "short_kv_elements_different": sum(short[:-1]),
        "short_hidden_elements_different": short[-1],
        "kv_elements": sum(x.size for x in tensors(actual)[:-1]),
        "hidden_elements": actual[0].size,
    }


def state_digest(state):
    """Fingerprint BF16 carry without persisting the tensors."""
    digest = sha256()
    for k, v in state.kv:
        for x in (k, v):
            digest.update(np.asarray(x.view(mx.uint16), dtype="<u2").tobytes())
    return digest.hexdigest()


def run_identity(model_path, tape, continuous):
    """Bind progress to exact inputs, code, model weights and configuration."""
    with (model_path / "model.safetensors").open("rb") as f:
        weights = sha256()
        for part in iter(lambda: f.read(1024 * 1024), b""):
            weights.update(part)
    here = Path(__file__).parent
    return {
        "format": 1,
        "tokens": continuous,
        "seed": SEED,
        "mlx": mx.__version__,
        "weights": weights.hexdigest(),
        "tape": sha256(tape.data).hexdigest(),
        "config": sha256((model_path / "config.json").read_bytes()).hexdigest(),
        "code": {
            name: sha256((here / name).read_bytes()).hexdigest()
            for name in ("check_seek.py", "native.py", "pages.py", "cone.py")
        },
    }


def save_progress(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def restore_progress(model, tape, saved, identity, indices):
    if saved["identity"] != identity:
        raise ValueError("Progress belongs to a different run")
    done = saved["done"]
    if (
        not 0 < done <= identity["tokens"]
        or done % STEP
        or (done % PAGE and done != identity["tokens"])
    ):
        raise ValueError("Invalid progress boundary")
    checks = saved["checks"]
    expected = sorted(i for i in indices if i < done // STEP)
    if [c["block"] for c in checks] != expected or any(
        c["reference"] != "sequential"
        or c["kv_bit_mismatches"]
        or c["hidden_bit_mismatches"]
        for c in checks
    ):
        raise ValueError("Invalid intermediate checks")
    # One bounded seek reconstructs the last block, even after a restart.
    state = carry(seek(model, tape, done // STEP - 1)[1])
    if state_digest(state) != saved["carry_sha256"]:
        raise ValueError("Reconstructed KV failed its checkpoint digest")
    return state


def audit(model, tape, continuous, progress=None, identity=None):
    """One real prefix run plus distant seeks checked with a longer warm-up."""
    total = tape.size // STEP
    stop = continuous // STEP
    indices = {LAYERS + 1, stop // 2, stop - 1}
    if stop == total:
        # One reproducibly sampled position in every 65,536-token page.
        rng = random.Random(SEED)
        stride = PAGE // STEP
        for i in range(0, total, stride):
            indices.add(rng.randrange(max(i, LAYERS + 1), min(i + stride, total)))
        indices.update([PAGE // STEP - 1, PAGE // STEP, total // 4, total * 3 // 4])
    state = State()
    outcomes = []
    completed = 0
    previous = 0.0
    resumed_at = []
    peak = 0
    begin = time.monotonic()
    if progress is not None and progress.exists():
        saved = json.loads(progress.read_text())
        state = restore_progress(model, tape, saved, identity, indices)
        completed = saved["done"]
        previous = saved["elapsed"]
        peak = saved["peak_mlx_bytes"]
        outcomes = saved["checks"]
        resumed_at = [*saved["resumed_at"], completed]
        print(f"Verified previous carry at {completed:,} tokens", flush=True)
    for start in range(completed, continuous, PAGE):
        page = tape.read(start, min(start + PAGE, continuous)).reshape(-1, STEP)
        for j, ids in enumerate(page):
            i = start // STEP + j
            result = step(model, state, ids)
            if not mx.all(mx.isfinite(result[0])).item():
                raise FloatingPointError(f"Non-finite states at block {i}")
            state = carry(result[1])
            if i in indices:
                outcomes.append(compare(model, tape, i, result, "sequential"))
        elapsed = previous + time.monotonic() - begin
        done = start + len(page) * STEP
        if progress is not None:
            save_progress(
                progress,
                {
                    "identity": identity,
                    "done": done,
                    "elapsed": elapsed,
                    "checks": outcomes,
                    "resumed_at": resumed_at,
                    "peak_mlx_bytes": max(peak, mx.get_peak_memory()),
                    "carry_sha256": state_digest(state),
                },
            )
        print(
            f"{done:,} sequential tokens, {len(outcomes)} seeks matched in {elapsed:.2f} s ({done / elapsed:.0f} tok/s)",
            flush=True,
        )
    # These are cross-checks, never counted as a continuous 4M pass. Begin
    # with a deliberately unrelated preceding tail from the first block.
    for index in sorted(
        {
            PAGE // STEP - 1,
            PAGE // STEP,
            PAGE // STEP + 1,
            total // 4,
            total // 2,
            total * 3 // 4,
            total - 1,
        }
    ):
        if index < stop or index < 2 * LAYERS + 1 or index >= total:
            continue
        state = carry(step(model, State(), tape.read(0, STEP))[1])
        ids = tape.read((index - 2 * LAYERS) * STEP, (index + 1) * STEP)
        for row in ids.reshape(-1, STEP):
            result = step(model, state, row)
            state = carry(result[1])
        outcomes.append(compare(model, tape, index, result, "double_warmup"))
        print(f"checked distant block {index:,}", flush=True)
    return {
        "checks": outcomes,
        "resumed_at": resumed_at,
        "audit_seconds": round(previous + time.monotonic() - begin, 3),
        "peak_mlx_bytes": max(peak, mx.get_peak_memory()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--sequential",
        type=int,
        default=8192,
        help="Real prefix length. Set 4194304 for a slow end-to-end check.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--progress",
        type=Path,
        help="Save or resume a local *.progress.json file after each page",
    )
    args = parser.parse_args()
    if args.progress and (
        not args.progress.name.endswith(".progress.json")
        or args.progress.resolve() == args.out.resolve()
    ):
        parser.error("Choose a separate *.progress.json path")
    if args.out.exists():
        parser.error("Choose an unused result path")
    if not 4096 <= args.sequential <= N or args.sequential % STEP:
        parser.error("Choose a multiple of 64 from 4096 through 4194304")
    tok = Tokenizer.from_file(str(args.model.expanduser() / "tokenizer.json"))
    data = {"seed": SEED, "sequential_tokens": args.sequential, "storage": []}
    for name in ["template", "noise", "python"]:
        tape, stats = build_and_check(tok, name, N)
        print(stats, flush=True)
        data["storage"].append(stats)
    mx.set_cache_limit(64 << 20)
    model, _ = load_model(args.model)
    data["seek_input"] = "python"
    identity = (
        run_identity(args.model.expanduser(), tape, args.sequential)
        if args.progress
        else None
    )
    data.update(audit(model, tape, args.sequential, args.progress, identity))
    args.out.write_text(json.dumps(data, indent=2) + "\n")
