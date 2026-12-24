"""Check how BF16 attention changes when an oracle selects historical pages."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from cone import Tape
from dense_heads import GROUP, group_attention
from dense_reference import BLOCK, CONTEXT, QUESTIONS, digest, identity, raw
from experiment import encode
from first_reply import CheckedArchive, ReplayCheck
from full_reference import settings
from joined_batch import generate
from native import DEFAULT_MODEL, LAYERS
from packed_kv import codec
from staged_dense import head

PAGE = 128
CUTOFFS = (8, 16, 32, 64, 88)
KEEP = (1, 8, 15)


def floats(a):
    return (raw(a).astype(np.uint32) << 16).view(np.float32)


def ranks(keys, queries, scale, prefix):
    """Score complete historical pages relative to the best logit per query."""
    if (
        prefix % PAGE
        or prefix < 16 * PAGE
        or len(keys) <= prefix
        or keys.ndim != 2
        or queries.shape != (GROUP, keys.shape[1])
    ):
        raise ValueError("Expected one head and an unpaged suffix")
    logits = keys @ queries.T * scale
    per_query = logits.max(0)
    history = keys[:prefix].reshape(-1, PAGE, keys.shape[1])
    page_max = logits[:prefix].reshape(-1, PAGE, GROUP).max(1)
    bounds = (
        history.max(1) @ np.maximum(queries, 0).T
        + history.min(1) @ np.minimum(queries, 0).T
    ) * scale
    if (
        not (np.isfinite(bounds).all() and np.isfinite(logits).all())
        or (page_max > bounds + 0.01).any()
    ):
        raise ValueError("Invalid page extrema")
    # A page can be weak for five query heads and still matter to the sixth.
    gap = (per_query - page_max).min(1)
    optimistic = (per_query - bounds).min(1)
    return np.argsort(gap, kind="stable"), {
        "pages": len(gap),
        "below": {str(d): int((gap > d).sum()) for d in CUTOFFS},
        "below_by_box": {str(d): int((optimistic > d).sum()) for d in CUTOFFS},
    }


def mask(order, k):
    if (
        k not in KEEP
        or not len(order)
        or len(order) % 16
        or not np.array_equal(np.sort(order), np.arange(len(order)))
    ):
        raise ValueError("Expected all page indices")
    selected = np.zeros(len(order), dtype=np.bool_)
    selected[order[: k * len(order) // 16]] = True
    return selected


class Observe(ReplayCheck):
    def __init__(self, capacity):
        super().__init__(capacity)
        self.rows = []

    def attend(self, q, scale, prefix, tail):
        expected = super().attend(q, scale, prefix, tail)
        if q.shape[2] != 1:
            return expected
        if self.live.head != len(self.rows) % 2 or q.shape != (1, GROUP, 1, 128):
            raise ValueError("Expected one decode row per group")
        end = prefix + tail[0].shape[2]
        k, v = [a[:, :, :end].view(mx.bfloat16) for a in self.live.arrays]
        ref = raw(expected).copy()
        order, info = ranks(floats(k)[0, 0], floats(q)[0, :, 0], float(scale), prefix)
        row = {
            "layer": len(self.rows) // 2,
            "head": self.live.head,
            **info,
            "changes": {},
        }
        for keep in KEEP:
            active = np.r_[
                np.repeat(mask(order, keep), PAGE), np.ones(end - prefix, dtype=bool)
            ]
            indices = mx.array(np.flatnonzero(active).astype(np.int32))
            # Keep all keys and the original reduction shape. Change only the selected values.
            erased = mx.where(
                mx.array(active)[None, None, :, None],
                v,
                mx.zeros((), dtype=mx.bfloat16),
            )
            fixed = group_attention(q, k, erased, scale)
            # Also test physically gathering K/V. This changes the reduction shape.
            gathered = group_attention(
                q, mx.take(k, indices, axis=2), mx.take(v, indices, axis=2), scale
            )
            mx.eval(fixed, gathered)
            mx.synchronize()
            row["changes"][str(keep)] = {
                "zero_v": int(np.count_nonzero(raw(fixed) != ref)),
                "gather_kv": int(np.count_nonzero(raw(gathered) != ref)),
            }
            del erased, fixed, gathered
        self.rows.append(row)
        if len(self.rows) % 8 == 0:
            print("groups", len(self.rows), flush=True)
        return expected


def run(a):
    mx.set_cache_limit(8 << 20)
    start = perf_counter()
    cfg = settings(a.model)
    codec()
    build = json.loads(a.build.read_bytes())
    tape = Tape((a.directory / "history.qbc").read_bytes())
    n = build["tokens_verified"]
    ids = tape.read(0, n)
    info = identity(a.model, tape if n == tape.size else Tape.build([ids]), ids)
    if info != build["identity"] or n > 524288 or n % (16 * PAGE):
        raise ValueError("Use a matching, page-aligned prefix up to 524288")
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    prompt = encode(tok, QUESTIONS[a.question])
    cap = n + len(prompt) + 1
    if len(prompt) <= 1 or (cap > CONTEXT and not a.extrapolate):
        raise ValueError("Check the prompt and explicit extrapolation setting")
    output = head(a.model)
    with ThreadPoolExecutor(4) as pool:
        archive = CheckedArchive(a.directory, build, pool, True)
        with Observe(cap) as space:
            predictions, times = generate(
                a.model,
                output,
                archive,
                space,
                {a.question: prompt},
                ids[-BLOCK:].tolist(),
                2,
                build["segments"][-1]["last"],
            )
            rows = space.rows
    if len(rows) != 2 * LAYERS:
        raise ValueError("Incomplete measurement")
    audit = json.loads(a.audit.read_bytes())
    # Validate the independent audit and compare only the two freshly computed predictions.
    branch = audit["branches"][a.question]
    if not (
        audit["method"] == "stock_layer_audit"
        and audit["passed"]
        and audit["anchor_tokens"] == 0
        and audit["independently_computed_rows"] == n
        and audit["identity"] == info
        and audit["context"] == cfg
        and audit["build_sha256"] == digest(a.build)
        and audit["layer_sha256"]
        == [x["kv_sha256"] for x in build["segments"][-1]["layers"]]
        and predictions == [{**branch, "scores": branch["scores"][:2]}]
    ):
        raise ValueError("Baseline differed from independent audit")
    summary = {}
    for keep in KEEP:
        summary[str(keep)] = {
            mode: {
                "different_values": sum(r["changes"][str(keep)][mode] for r in rows),
                "affected_heads": sum(r["changes"][str(keep)][mode] > 0 for r in rows),
            }
            for mode in ("zero_v", "gather_kv")
        }
    return {
        "identity": info,
        "question": a.question,
        "settings": cfg,
        "script": digest(Path(__file__)),
        "build": digest(a.build),
        "audit": digest(a.audit),
        "page_size": PAGE,
        "pages": sum(r["pages"] for r in rows),
        "matched_baseline": 2,
        "observed_step": 2,
        "values": len(rows) * GROUP * 128,
        "below": {
            k: {str(d): sum(r[k][str(d)] for r in rows) for d in CUTOFFS}
            for k in ("below", "below_by_box")
        },
        "summary": summary,
        "rows": rows,
        "step_seconds": times,
        "seconds": perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("directory", "build", "audit", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--question", type=int, choices=range(len(QUESTIONS)), default=0)
    p.add_argument("--extrapolate", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Output exists")
    res = run(a)
    with a.out.open("x") as f:
        json.dump(res, f, indent=2)
        f.write("\n")
