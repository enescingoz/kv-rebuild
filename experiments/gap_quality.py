"""Move a 512-token query while keeping exactly the same physical prefix.

A gap contains no keys, values or padding. This is a controlled perturbation
of position indices, never evidence for a context as large as the highest ID.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from check_seek import N, save_progress
from cone import Tape
from dense_reference import BLOCK, CONTEXT, digest, identity, measure
from full_reference import init_cache, pass_rows, settings
from native import DEFAULT_MODEL, LAYERS
from packed_archive import FORMAT, PackedArchive
from position_quality import metrics
from staged_dense import decoder, head
from streamed_reference import FullWidthBuffer

HISTORY = 16384
POSITIONS = (HISTORY, CONTEXT, 2 * CONTEXT, N - BLOCK)
OFFSETS = (N // 4, N // 2, 3 * N // 4)


class Shifted:
    """Let only the rotary embedding see the artificial position."""

    def __init__(self, prefix, position):
        n = 0 if prefix is None else prefix.offset
        if not 0 <= n <= position <= N - BLOCK:
            raise ValueError("Invalid gap")
        self.prefix = prefix
        self.offset = position
        self.rows = n
        self.used = False

    def update_and_fetch(self, k, v):
        if self.used or k.shape[2] != BLOCK or v.shape != k.shape:
            raise ValueError("One block per branch")
        self.used = True
        tensors = (k, v) if self.prefix is None else self.prefix.update_and_fetch(k, v)
        if any(t.shape[2] != self.rows + BLOCK for t in tensors):
            raise ValueError("Gap must not contain physical rows")
        self.keys, self.values = tensors
        return tensors


def inputs(a):
    native = json.loads(a.native.read_bytes())
    build = json.loads(a.build.read_bytes())
    ref = json.loads(a.quality.read_bytes())
    manifest = json.loads((a.directory / "packed.json").read_bytes())
    tape = Tape((a.directory / "history.qbc").read_bytes())
    ids = tape.read(0, CONTEXT)
    info = identity(a.model, Tape.build([ids]), ids)
    # The immutable first segment may be part of a longer sealed build.
    first = {"format": FORMAT, "identity": info, "segments": manifest["segments"][:1]}
    if (
        native["identity"] != info
        or build["identity"] != info
        or digest(a.native) != build["reference_sha256"]
        or sha256(json.dumps(first, indent=2).encode()).hexdigest()
        != build["manifest_sha256"]
        or ref["history_sha256"] != sha256(tape.data).hexdigest()
        or tape.size != N
        or ref["context"] != settings(a.model)
        or manifest["format"] != FORMAT
        or len(native["layer_sha256"]) != LAYERS
    ):
        raise ValueError("Use a matching native build, tape and controls")
    store = PackedArchive(a.directory, info, first["segments"])
    test = {i: tape.read(i, i + BLOCK) for i in (HISTORY, *OFFSETS)}
    controls = {}
    for i in OFFSETS:
        record = next(
            r for r in ref["cases"] if r["kind"] == "held_out" and r["offset"] == i
        )
        if sha256(test[i].tobytes()).hexdigest() != record["block_sha256"]:
            raise ValueError("Changed held-out text")
        controls[i] = record["reset"]
    return store, native, controls, test


def plan(positions):
    if (
        not positions
        or sorted(set(positions)) != list(positions)
        or not all(HISTORY <= p <= N - BLOCK for p in positions)
    ):
        raise ValueError("Duplicate or out-of-range positions")
    cases = [(HISTORY, HISTORY, HISTORY)]
    for i in OFFSETS:
        cases.append((i, 0, 0))
        for p in positions:
            cases.extend(((i, p, 0), (i, p, HISTORY)))
    return cases


def run(a):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise ValueError("Use the same MLX Metal device as the control")
    t = perf_counter()
    mx.set_cache_limit(8 << 20)
    store, native, controls, test = inputs(a)
    cases = plan(a.positions)
    out = head(a.model)
    embeddings = {
        i: out.embed_tokens(mx.array(row, dtype=mx.int32)[None])
        for i, row in test.items()
    }
    mx.eval(list(embeddings.values()))
    states = [embeddings[i] for i, _, _ in cases]
    for j in range(LAYERS):
        block = decoder(a.model, j)
        cache = FullWidthBuffer(
            init_cache(j, CONTEXT, CONTEXT, store, native["layer_sha256"])
        )
        cache.trim(CONTEXT - HISTORY)
        for k, (_, pos, n) in enumerate(cases):
            fork = Shifted(cache if n else None, pos)
            rows = [states[k]]
            pass_rows(block, fork, rows)
            if (
                not fork.used
                or (n and cache.trim(BLOCK) != BLOCK)
                or cache.offset != HISTORY
            ):
                raise ValueError("Branch contaminated history")
            states[k] = rows[0]
        del cache, fork, block
        if (j + 1) % 7 == 0:
            print(j + 1, round(perf_counter() - t, 2), flush=True)
    if (
        store.packed_read != store.packed_bytes
        or store.bytes_read != native["identity"]["kv_bytes"]
    ):
        raise ValueError("Historical KV load count")
    control = measure(out, out.norm(states[0]))
    if control != native["blocks"][HISTORY // BLOCK]:
        raise ValueError("Contiguous branch failed stock control")
    results = []
    for (off, pos, n), x in zip(cases[1:], states[1:], strict=True):
        h = out.norm(x)
        score = metrics(out.embed_tokens.as_linear, h, test[off].tolist())
        if pos == 0 and score != controls[off]:
            raise ValueError("Fresh block score changed")
        results.append(
            {
                "offset": off,
                "position": pos,
                "history": n,
                "scores": measure(out, h),
                "quality": score,
            }
        )
    return {
        "sha256": {k: digest(getattr(a, k)) for k in ("native", "build", "quality")},
        "script": digest(Path(__file__)),
        "context": settings(a.model),
        "positions": a.positions,
        "input_tape_sha256": digest(a.directory / "history.qbc"),
        "control": control,
        "layers": LAYERS,
        "max_physical_rows": HISTORY + BLOCK,
        "packed_bytes_read": store.packed_read,
        "cases": results,
        "elapsed_s": perf_counter() - t,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("native", "quality", "build", "directory", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--positions", nargs="+", type=int, default=list(POSITIONS))
    p.add_argument("--extrapolate", action="store_true", required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Use a fresh output")
    report = run(a)
    save_progress(a.out, report)
    print(len(report["cases"]), report["elapsed_s"])
