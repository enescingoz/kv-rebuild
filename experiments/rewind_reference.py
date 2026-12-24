"""Visit every block in order. Record cursor references independently of retrieval."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from alias_replication import make_aliases
from check_seek import N, save_progress, state_digest, step
from cone import PAGE, carry
from dense_reference import digest
from native import DEFAULT_MODEL, State, load_model
from pages import STEP
from rewind import Cursor


def identity(model_path, tape, steps):
    return {
        "tokens": tape.size,
        "tape_sha256": sha256(tape.data).hexdigest(),
        "archive_bytes": len(tape.data),
        "weights_sha256": digest(model_path / "model.safetensors"),
        "steps": steps,
        "mlx": mx.__version__,
    }


def forward_reference(model, tape, spans, steps, progress):
    targets = defaultdict(list)
    for i, (a, b) in enumerate(spans):
        if not 0 <= a < b <= tape.size:
            raise ValueError("Bad span")
        targets[(b - 1) // STEP].append((i, b))
    state = State()
    rows = [None] * len(spans)
    for base in range(0, tape.size, PAGE):
        ids = tape.read(base, base + PAGE).reshape(-1, STEP)
        for j, chunk in enumerate(ids):
            block_start = base + j * STEP
            hidden, full = step(model, state, chunk)
            previous = state.size
            state = carry(full)
            for i, end in targets.get(block_start // STEP, ()):
                # This route sees the actual future within the causal block.
                # Select only rows through the target after the full forward.
                n = end - block_start
                retained = full.gather(np.arange(previous + n))
                cursor = Cursor(hidden[:, n - 1 : n, :], retained, end)
                before = state_digest(state)
                rows[i] = {
                    "span": spans[i],
                    "reference": cursor.signature(model, steps),
                }
                if state_digest(state) != before:
                    raise RuntimeError("Probe mutated the main stream")
        progress(base + PAGE, rows)
    if any(r is None for r in rows):
        raise ValueError("Incomplete sequential reference")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, default=N)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not PAGE <= a.tokens <= N or a.tokens % PAGE or not 1 <= a.steps <= 64:
        p.error("Use 1 to 64 pages and 1 to 64 predictions")
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Use a new output file")
    mx.set_cache_limit(64 << 20)
    model, tok = load_model(a.model)
    tape, qs = make_aliases(tok, a.tokens)
    info = identity(a.model, tape, a.steps)
    started = perf_counter()
    progress = a.out.with_suffix(".progress.json")

    def record(end, rows):
        elapsed = perf_counter() - started
        save_progress(
            progress,
            {"identity": info, "processed": end, "rows": rows, "elapsed_s": elapsed},
        )
        print(end, sum(r is not None for r in rows), round(elapsed, 2), flush=True)

    rows = forward_reference(model, tape, [q.evidence[0] for q in qs], a.steps, record)
    report = {
        "identity": info,
        "processed": tape.size,
        "rows": rows,
        "elapsed_s": perf_counter() - started,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }
    with a.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    progress.unlink()


if __name__ == "__main__":
    main()
