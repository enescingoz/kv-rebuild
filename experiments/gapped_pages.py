"""Test fixed-shape page substitution after all six queries clear a score gap.

Simulation only. The full archive is read and validated. The baseline outputs
are measured at the live inputs, never used for choosing the substitution.
"""

import argparse
import json
from collections import Counter, defaultdict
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
from joined_batch import generate, verify
from native import DEFAULT_MODEL, LAYERS
from packed_kv import codec
from page_effect import PAGE, floats
from staged_dense import head


def box(keys):
    if len(keys) % (PAGE) or not len(keys) or keys.ndim != 2:
        raise ValueError("Expected complete historical pages")
    pages = keys.reshape(-1, PAGE, keys.shape[1])
    return pages.min(1), pages.max(1)


def skip_pages(extrema, keys, suffix, q, scale, gap):
    """Decide using two BF16 extrema per coordinate plus retained seed pages."""
    low, high = extrema
    if (
        not np.isfinite(gap)
        or gap <= 0
        or len(low) * PAGE != len(keys)
        or q.shape != (GROUP, keys.shape[1])
        or not len(suffix)
        or scale <= 0
    ):
        raise ValueError("Invalid bound inputs")
    upper = (high @ np.maximum(q, 0).T + low @ np.minimum(q, 0).T) * scale
    if not np.isfinite(upper).all():
        raise ValueError("Nonfinite score")
    # The exact best possible scores are unknown. Use only values from pages
    # we always keep and the private suffix as a lower estimate of each maximum.
    seeds = np.unique(np.r_[0, len(low) - 1, upper.argmax(0)])
    fixed = keys.reshape(len(low), PAGE, -1)[seeds].reshape(-1, keys.shape[1])
    base = np.maximum((fixed @ q.T).max(0), (suffix @ q.T).max(0)) * scale
    weak = (base - upper).min(1) > gap
    weak[seeds] = False
    return weak


class Substitute(ReplayCheck):
    def __init__(self, capacity, gap):
        super().__init__(capacity)
        self.gap = gap
        self.rows = defaultdict(Counter)
        self.tally = Counter()
        self.key_arrays = None

    def load(self, store, layer, head, prefix):
        self.key_arrays = None
        super().load(store, layer, head, prefix)
        self.address = (layer, head)

    def record(self, **items):
        self.rows[str(self.address[0])].update(items)
        self.tally.update(items)

    def attend(self, q, scale, prefix, tail):
        exact = super().attend(q, scale, prefix, tail)
        if q.shape[2] != 1:
            return exact
        if prefix != self.live.available:
            raise ValueError("Unexpected shortened branch")
        end = prefix + tail[0].shape[2]
        k, v = [x[:, :, :end].view(mx.bfloat16) for x in self.live.arrays]
        if self.key_arrays is None:
            keys = floats(k[:, :, :prefix])[0, 0]
            self.key_arrays = keys, box(keys)
        keys, extrema = self.key_arrays
        weak = skip_pages(
            extrema,
            keys,
            floats(k[:, :, prefix:])[0, 0],
            floats(q)[0, :, 0],
            float(scale),
            self.gap,
        )
        count = int(weak.sum())
        self.record(groups=1, pages=len(weak), weak=count, tests=GROUP * 128)
        if not count:
            return exact
        # Reuse a single sentinel key from a weak page so every omitted row
        # stays far below the retained scores of all six queries. Charge that
        # entire page as retained. Preserve grouping, positions and strides.
        anchor = int(weak.argmax())
        weak[anchor] = False
        if not weak.any():
            return exact
        weak_rows = np.r_[np.repeat(weak, PAGE), np.zeros(end - prefix, dtype=bool)]
        omit = mx.array(weak_rows)[None, None, :, None]
        subkeys = mx.where(omit, k[:, :, anchor * PAGE : anchor * PAGE + 1], k)
        subvalues = mx.where(omit, mx.zeros((), dtype=mx.bfloat16), v)
        output = group_attention(q, subkeys, subvalues, scale)
        mx.eval(output)
        mx.synchronize()
        changed = int(np.count_nonzero(raw(output) != raw(exact)))
        self.record(
            substituted_groups=1,
            substituted_pages=count - 1,
            changed=changed,
            changed_groups=int(changed > 0),
        )
        # Never fall back on a mismatch. Let any difference propagate.
        return output


def run(a):
    start = perf_counter()
    cfg = settings(a.model)
    mx.set_cache_limit(8 << 20)
    codec()
    build = json.loads(a.build.read_bytes())
    tape = Tape((a.directory / "history.qbc").read_bytes())
    n = build["tokens_verified"]
    ids = tape.read(0, n)
    info = identity(a.model, tape if n == tape.size else Tape.build([ids]), ids)
    if info != build["identity"] or not BLOCK < n <= 524288 or not 0 < a.gap <= 128:
        raise ValueError("Check length, gap and tape")
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    prompts = {i: encode(tok, q) for i, q in enumerate(QUESTIONS)}
    cap = n + max(map(len, prompts.values())) + 3
    if min(map(len, prompts.values())) <= 1 or (cap > CONTEXT and not a.extrapolate):
        raise ValueError("Check prompt lengths and explicit extrapolation")
    audit = json.loads(a.audit.read_bytes())
    baseline = json.loads(a.probe.read_bytes())
    if digest(a.probe) != audit["probe_sha256"]:
        raise ValueError("Probe does not match audit")
    reference = [
        {k: row[k] for k in ("prefix", "question", "input_tokens", "scores")}
        for row in baseline["branches"]
    ]
    verify(audit, build, digest(a.build), info, cfg, reference)
    output = head(a.model)
    with ThreadPoolExecutor(4) as pool:
        archive = CheckedArchive(a.directory, build, pool, True)
        with Substitute(cap, a.gap) as space:
            predictions, times = generate(
                a.model,
                output,
                archive,
                space,
                prompts,
                ids[-BLOCK:].tolist(),
                4,
                build["segments"][-1]["last"],
            )
            rows, total = space.rows, space.tally
            if total["groups"] != 2 * LAYERS * 3 * len(prompts):
                raise ValueError("Missing steps")
    paired = [
        (x, y)
        for r, s in zip(predictions, audit["branches"], strict=True)
        for x, y in zip(r["scores"], s["scores"], strict=True)
    ]
    if len(paired) != 12:
        raise ValueError("Wrong step count")
    if predictions == audit["branches"]:
        verify(audit, build, digest(a.build), info, cfg, predictions)
    return {
        "identity": info,
        "context": cfg,
        "gap": a.gap,
        "page_size": PAGE,
        "probe": digest(a.probe),
        "script": digest(Path(__file__)),
        "build": digest(a.build),
        "audit": digest(a.audit),
        "steps": len(paired),
        "scores_matched": sum(x == y for x, y in paired),
        "tokens_matched": sum(x["token"] == y["token"] for x, y in paired),
        "tally": total,
        "by_layer": rows,
        "step_s": times,
        "packed_read": archive.packed_read,
        "packed_bytes": archive.packed_bytes,
        "extrema_bytes_if_saved": (n // PAGE) * 2 * LAYERS * 128 * 2 * 2,
        "seconds": perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("directory", "build", "audit", "probe", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--extrapolate", action="store_true")
    p.add_argument("--gap", type=float, default=24.0)
    a = p.parse_args()
    if a.out.exists():
        p.error("Output exists")
    res = run(a)
    with a.out.open("x") as f:
        json.dump(res, f, indent=2)
        f.write("\n")
