"""Does keeping a chosen attention probability preserve downstream predictions?"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from cone import Tape
from dense_archive import ForkLayer
from dense_batch import LayerView
from dense_heads import GROUP, group_attention, split_step
from dense_reference import digest, identity
from first_reply import CheckedArchive
from full_reference import settings
from native import DEFAULT_MODEL, LAYERS
from packed_kv import LENGTH, encode_page
from page_effect import PAGE, floats
from page_holdout import LENGTHS, sample
from page_mass import distribution
from staged_dense import head
from unified_head import UnifiedHead

TARGETS = (1.0, 0.9, 0.99, 0.999, 0.9999, 0.99999)


def select(pages, tail, goal):
    """Union the per-query shortest descending-mass lists. Always include the tail."""
    if (
        pages.ndim != 2
        or len(pages) == 0
        or tail.shape != (pages.shape[1],)
        or not 0 < goal <= 1
        or not np.isfinite(pages).all()
        or (pages < 0).any()
        or (tail < 0).any()
        or not np.allclose(pages.sum(0) + tail, 1, rtol=0, atol=1e-9)
    ):
        raise ValueError("Invalid probability table")
    keep = np.full(len(pages), goal == 1, dtype=bool)
    for query, extra in zip(pages.T, tail, strict=True):
        if extra >= goal or goal == 1:
            continue
        order = np.argsort(-query, kind="stable")
        stop = np.searchsorted(query[order].cumsum(), goal - extra) + 1
        keep[order[:stop]] = True
    achieved = tail + pages[keep].sum(0)
    if np.min(achieved) < goal - 1e-9:
        raise ValueError("Coverage target missed")
    return keep, achieved


class MassHeads(UnifiedHead):
    """One group of sibling branches per question. Only a single decode step is pruned."""

    def __init__(self, n):
        super().__init__(n + max(LENGTHS) + 1)
        self.n = n
        self.costs = {goal: [] for goal in TARGETS}
        self.prune = False
        self.calls = 0
        self.repacked_bytes = 0

    def load(self, store, layer, head_id, prefix):
        super().load(store, layer, head_id, prefix)
        if not self.prune:
            return
        if self.calls not in (0, len(TARGETS) * len(LENGTHS)):
            raise ValueError("Incomplete head")
        self.calls = 0
        width = PAGE * 256
        self.prices = np.asarray(
            [
                sum(
                    LENGTH.size + len(encode_page(buf[i : i + width]))
                    for buf in self.buffers
                )
                for i in range(0, prefix * 256, width)
            ]
        )
        self.repacked_bytes += int(self.prices.sum())
        if head_id == 1:
            print("layer", layer + 1, flush=True)

    def attention(self, q, k, v, scale):
        if not self.prune:
            return group_attention(q, k, v, scale)
        if q.shape != (1, GROUP, 1, 128) or k.shape != v.shape or k.shape[2] <= self.n:
            raise ValueError("Expected one next-token query")
        goal = TARGETS[self.calls % len(TARGETS)]
        self.calls += 1
        if goal == 1:
            self.costs[goal].append((len(self.prices), int(self.prices.sum()), 1.0))
            return group_attention(q, k, v, scale)
        prob = distribution(floats(k)[0, 0], floats(q)[0, :, 0], float(scale))
        pages = prob[: self.n].reshape(-1, PAGE, GROUP).sum(1)
        keep, actual = select(pages, prob[self.n :].sum(0), goal)
        self.costs[goal].append(
            (int(keep.sum()), int(self.prices[keep].sum()), float(actual.min()))
        )
        if keep.all():
            return group_attention(q, k, v, scale)
        include = np.r_[np.repeat(keep, PAGE), np.ones(len(prob) - self.n, dtype=bool)]
        ids = mx.array(np.flatnonzero(include).astype(np.int32))
        return group_attention(
            q, mx.take(k, ids, axis=2), mx.take(v, ids, axis=2), scale
        )


def compare(scores, expected, costs, payload):
    totals = {}
    for j, goal in enumerate(TARGETS):
        selected = scores[j :: len(TARGETS)]
        pairs = list(zip(selected, expected, strict=True))
        if len(pairs) != len(LENGTHS) or len(costs[goal]) != 2 * LAYERS * len(pairs):
            raise ValueError("Missing prompts or heads")
        count, price, mass = zip(*costs[goal], strict=True)
        totals[str(goal)] = {
            "min_probability": min(mass),
            "pages": sum(count),
            "selected_payload_bytes": sum(price),
            "fraction": sum(price) / (payload * len(pairs)),
            "ids": sum(a["token"] == b["token"] for a, b in pairs),
            "full_records": sum(a == b for a, b in pairs),
            "predictions": selected,
        }
        if goal == 1 and (sum(price) != payload * len(pairs) or selected != expected):
            raise ValueError("Dense branch or page accounting failed")
    return totals


def run(a):
    if not a.extrapolate:
        raise ValueError("Explicit extrapolation required")
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    frozen = json.loads(a.control.read_bytes())
    build = json.loads(a.build.read_bytes())
    path = a.directory / "history.qbc"
    n = build["tokens_verified"]
    if (
        n != 262144
        or frozen["build"] != digest(a.build)
        or frozen["settings"] != settings(a.model)
        or frozen["teacher_forced_steps"] != 2
        or digest(path) != frozen["archive_sha256"]
        or frozen["scripts"]["page_holdout"]
        != digest(Path(__file__).with_name("page_holdout.py"))
    ):
        raise ValueError("Need the original 262K control")
    tape = Tape(path.read_bytes())
    ids = tape.read(0, n)
    info = identity(a.model, Tape.build([ids]), ids)
    choices = sample(tape, n, 2)
    if (
        info != build["identity"]
        or info != frozen["identity"]
        or list(choices) != frozen["start_offsets"]
    ):
        raise ValueError("Wrong positions or model")
    output = head(a.model)
    with ThreadPoolExecutor(4) as pool:
        store = CheckedArchive(a.directory, build, pool, True)
        view = LayerView(store, n)
        caches = [[ForkLayer(view, i, n) for i in range(LAYERS)] for _ in choices]
        work = MassHeads(n)
        first = split_step(
            a.model,
            output,
            view,
            caches,
            [p[0] for p in choices.values()],
            scratch=work,
        )
        if first != [p[0] for p in frozen["reference"]]:
            raise ValueError("Dense prompt disagreement")
        # project() assigns fresh K/V arrays on append. Share only the immutable prompt.
        forks = [[copy(c) for c in branch] for branch in caches for _ in TARGETS]
        query = [seq[1] for seq in choices.values() for _ in TARGETS]
        work.prune = True
        scores = split_step(a.model, output, view, forks, query, scratch=work)
        if store.packed_read != 2 * store.packed_bytes:
            raise ValueError("Wrong byte count")
        results = compare(
            scores, [p[1] for p in frozen["reference"]], work.costs, work.repacked_bytes
        )
    return {
        "script": digest(Path(__file__)),
        "control": digest(a.control),
        "build": digest(a.build),
        "page": PAGE,
        "all_keys_read": True,
        "teacher_forced": True,
        "dense_prompt_checks": len(first),
        "packed_bytes_read": store.packed_read,
        "repacked_bytes_per_scan": work.repacked_bytes,
        "results": results,
        "seconds": perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("directory", "build", "control", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--extrapolate", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output")
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print([(k, r["ids"], r["full_records"]) for k, r in result["results"].items()])
