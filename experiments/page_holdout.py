"""Teacher-force fresh source continuations and score page replacement at all layers."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from cone import Tape
from dense_archive import ForkLayer
from dense_batch import LayerView
from dense_heads import split_step
from dense_reference import CONTEXT, digest, identity, measure
from first_reply import CheckedArchive
from full_reference import init_cache, settings
from gapped_pages import Substitute
from native import DEFAULT_MODEL, LAYERS
from packed_archive import PackedArchive
from packed_kv import codec
from prefix_audit import check_branches, control_hashes
from staged_dense import decoder, head

LENGTHS = (3, 5, 6, 7, 8, 9, 15, 23, 32, 47, 64, 91)
SEED = 384051


def sample(tape, n, steps):
    if not 2 <= steps <= 4 or n + max(LENGTHS) + steps > tape.size:
        raise ValueError("Need at least two steps and a longer unseen suffix")
    rng = np.random.default_rng(SEED)
    choices = {}
    for width in LENGTHS:
        for _ in range(256):
            start = int(rng.integers(n, tape.size - width - steps + 1))
            if any(abs(s - start) < max(LENGTHS) + steps for s in choices):
                continue
            ids = tape.read(start, start + width + steps - 1).tolist()
            choices[start] = [ids[:width], *[[i] for i in ids[width:]]]
            break
        else:
            raise ValueError("Insufficient source intervals")
    return choices


def reference(path, model, info, hashes, inputs):
    n = info["tokens"]
    archive = PackedArchive(path, info)
    embed = head(model).embed_tokens
    hidden = [[embed(mx.array(row, dtype=mx.int32)[None]) for row in x] for x in inputs]
    mx.eval(hidden)
    del embed
    mx.clear_cache()
    for i in range(LAYERS):
        cache = init_cache(i, n, n, archive, hashes)
        layer = decoder(model, i)
        check_branches(layer, cache, n, hidden)
        del cache, layer
        mx.clear_cache()
        if (i + 1) % 7 == 0:
            print("reference", i + 1, flush=True)
    if (
        archive.packed_read != archive.packed_bytes
        or archive.bytes_read != info["kv_bytes"]
    ):
        raise ValueError("Incomplete full-width pass")
    out = head(model)
    return [[measure(out, out.norm(x)) for x in row] for row in hidden]


def run(a):
    mx.set_cache_limit(8 << 20)
    start = perf_counter()
    cfg = settings(a.model)
    codec()
    build = json.loads(a.build.read_bytes())
    tape = Tape((a.directory / "history.qbc").read_bytes())
    n = build["tokens_verified"]
    ids = tape.read(0, n)
    info = identity(a.model, Tape.build([ids]), ids)
    if info != build["identity"] or not 2048 <= n <= 524288 or not 0 < a.gap <= 128:
        raise ValueError("Invalid history or settings")
    choices = sample(tape, n, a.steps)
    inputs = list(choices.values())
    capacity = n + max(LENGTHS) + a.steps - 1
    if capacity > CONTEXT and not a.extrapolate:
        raise ValueError("Explicit extrapolation required")
    output = head(a.model)
    with ThreadPoolExecutor(4) as workers:
        archive = CheckedArchive(a.directory, build, workers, True)
        if n != archive.size:
            raise ValueError("History size mismatch")
        view = LayerView(archive, n)
        caches = [[ForkLayer(view, i, n) for i in range(LAYERS)] for _ in inputs]
        candidate = [[] for _ in inputs]
        with Substitute(capacity, a.gap) as space:
            for step in range(a.steps):
                scores = split_step(
                    a.model,
                    output,
                    view,
                    caches,
                    [seq[step] for seq in inputs],
                    scratch=space,
                )
                for row, r in zip(candidate, scores, strict=True):
                    row.append(r)
                print(
                    "candidate", step + 1, round(perf_counter() - start, 2), flush=True
                )
            tallies = space.tally
            if (
                tallies["groups"] != 2 * LAYERS * len(inputs) * (a.steps - 1)
                or archive.packed_read != a.steps * archive.packed_bytes
            ):
                raise ValueError("Incomplete candidate run")
        del caches, output, space
    mx.clear_cache()
    split = perf_counter() - start
    audit = json.loads(a.audit.read_bytes())
    hashes = control_hashes(audit, info, cfg)
    if audit["build_sha256"] != digest(a.build) or hashes != [
        r["kv_sha256"] for r in build["segments"][-1]["layers"]
    ]:
        raise ValueError("Invalid build anchor")
    expected = reference(a.directory, a.model, info, hashes, inputs)
    pairs = [
        (x, y)
        for l, r in zip(candidate, expected, strict=True)
        for x, y in zip(l, r, strict=True)
    ]
    return {
        "settings": cfg,
        "identity": info,
        "seed": SEED,
        "lengths": LENGTHS,
        "start_offsets": list(choices),
        "archive_bytes": len((a.directory / "history.qbc").read_bytes()),
        "archive_sha256": digest(a.directory / "history.qbc"),
        "audit": digest(a.audit),
        "build": digest(a.build),
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("page_holdout", "gapped_pages", "prefix_audit", "full_reference")
        },
        "gap": a.gap,
        "teacher_forced_steps": a.steps,
        "tally": tallies,
        "scores_matched": sum(x == y for x, y in pairs),
        "tokens_matched": sum(x["token"] == y["token"] for x, y in pairs),
        "total": len(pairs),
        "candidate": candidate,
        "reference": expected,
        "candidate_s": split,
        "seconds": perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("directory", "build", "audit", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--gap", type=float, default=8.0)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--extrapolate", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new file")
    result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
