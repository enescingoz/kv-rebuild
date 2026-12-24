"""Estimate optimistic page and payload requirements for attention-mass retention.

This measures a necessary condition for a specified coverage objective. It
does not bound arithmetic error or establish bit-exact agreement after pruning.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from cone import Tape
from dense_reference import BLOCK, CONTEXT, QUESTIONS, digest, identity
from experiment import encode
from first_reply import CheckedArchive, ReplayCheck
from full_reference import settings
from joined_batch import generate, verify
from native import DEFAULT_MODEL, LAYERS
from packed_kv import codec, encode_page
from page_effect import PAGE, floats
from staged_dense import head

EPS = (1e-1, 1e-2, 1e-4, 1e-6, 1e-8)
WIDTHS = (8, 32, 128)


def minimum(mass, need, prices=None):
    """Relax the simultaneous constraints to each head and their sum."""
    mass = np.asarray(mass, dtype=np.float64)
    need = np.asarray(need, dtype=np.float64)
    if mass.ndim != 2 or need.shape != (mass.shape[1],) or not len(mass):
        raise ValueError("Invalid query dimensions")
    if (
        not np.isfinite(mass).all()
        or not np.isfinite(need).all()
        or (mass < 0).any()
        or (need < 0).any()
        or (mass.sum(0) + 1e-10 < need).any()
    ):
        raise ValueError("Invalid or insufficient probability mass")
    if prices is not None:
        prices = np.asarray(prices, dtype=np.float64)
        if (
            prices.shape != (len(mass),)
            or not np.isfinite(prices).all()
            or (prices <= 0).any()
        ):
            raise ValueError("Expected positive prices")
    limits = []
    for column, required in zip(
        [*mass.T, mass.sum(1)], [*need, need.sum()], strict=True
    ):
        # Relax tiny floating discrepancies in the optimistic direction.
        required = max(0.0, float(required) - 1e-11)
        if not required:
            limits.append(0.0)
            continue
        order = np.argsort(
            -(column if prices is None else column / prices), kind="stable"
        )
        acc = np.cumsum(column[order])
        last = int(np.searchsorted(acc, required))
        if last >= len(order):
            raise ValueError("Could not reach requested mass")
        if prices is None:
            limits.append(last + 1)
        else:
            r = required - (acc[last - 1] if last else 0.0)
            j = order[last]
            limits.append(prices[order[:last]].sum() + r * prices[j] / column[j])
    return float(max(limits))


def profile(prob, n, prices):
    if (
        prob.ndim != 2
        or n <= 0
        or len(prob) <= n
        or n % PAGE
        or (prob < 0).any()
        or not np.allclose(prob.sum(0), 1.0, atol=1e-9, rtol=0)
    ):
        raise ValueError("Check distribution and suffix")
    suffix = prob[n:].sum(0)
    result = {}
    for length in WIDTHS:
        pages = prob[:n].reshape(-1, length, prob.shape[1]).sum(1)
        for epsilon in EPS:
            need = np.maximum(0.0, 1.0 - epsilon - suffix)
            row = result.setdefault(str(epsilon), {})
            row[str(length)] = int(minimum(pages, need))
            if length == PAGE:
                row["fractional_payload"] = minimum(pages, need, prices)
    return result


def distribution(keys, q, scale):
    parts = [
        (keys[a : a + 8192].astype(np.float64) @ q.astype(np.float64).T) * scale
        for a in range(0, len(keys), 8192)
    ]
    x = np.concatenate(parts)
    x -= x.max(0)
    np.exp(x, out=x)
    return x / x.sum(0)


class Profile(ReplayCheck):
    def __init__(self, capacity):
        super().__init__(capacity)
        self.rows = []

    def attend(self, q, scale, prefix, tail):
        actual = super().attend(q, scale, prefix, tail)
        if q.shape[2] != 1:
            return actual
        n = prefix
        end = n + tail[0].shape[2]
        keys = self.live.arrays[0][:, :, :end].view(mx.bfloat16)
        prob = distribution(floats(keys)[0, 0], floats(q)[0, :, 0], float(scale))
        width = PAGE * 256
        prices = np.array(
            [
                sum(len(encode_page(buf[j : j + width])) for buf in self.live.buffers)
                for j in range(0, n * 256, width)
            ],
            dtype=np.int64,
        )
        row = profile(prob, n, prices)
        self.rows.append(
            {
                "head": self.live.head,
                "layer": len(self.rows) // 2,
                "payload": int(prices.sum()),
                "coverage": row,
            }
        )
        if len(self.rows) % 4 == 0:
            print(len(self.rows), "groups", flush=True)
        return actual


def run(a):
    mx.set_cache_limit(8 << 20)
    start = perf_counter()
    codec()
    cfg = settings(a.model)
    build = json.loads(a.build.read_bytes())
    tape = Tape((a.directory / "history.qbc").read_bytes())
    n = build["tokens_verified"]
    ids = tape.read(0, n)
    info = identity(a.model, tape if n == tape.size else Tape.build([ids]), ids)
    if info != build["identity"] or not 2048 <= n <= 524288:
        raise ValueError("Invalid history")
    audit = json.loads(a.audit.read_bytes())
    probe = json.loads(a.probe.read_bytes())
    if digest(a.probe) != audit["probe_sha256"]:
        raise ValueError("Wrong control")
    branches = [
        {k: r[k] for k in ("question", "prefix", "input_tokens", "scores")}
        for r in probe["branches"]
    ]
    verify(audit, build, digest(a.build), info, cfg, branches)
    prompt = encode(
        Tokenizer.from_file(str(a.model / "tokenizer.json")), QUESTIONS[a.question]
    )
    cap = n + len(prompt) + 1
    if len(prompt) <= 1 or (cap > CONTEXT and not a.extrapolate):
        raise ValueError("Check prompt length or extrapolation")
    with ThreadPoolExecutor(4) as pool:
        archive = CheckedArchive(a.directory, build, pool, True)
        with Profile(cap) as space:
            predicted, _ = generate(
                a.model,
                head(a.model),
                archive,
                space,
                {a.question: prompt},
                ids[-BLOCK:].tolist(),
                2,
                build["segments"][-1]["last"],
            )
            rows = space.rows
    expected = branches[a.question]
    if len(rows) != 2 * LAYERS or predicted != [
        {**expected, "scores": expected["scores"][:2]}
    ]:
        raise ValueError("Incomplete or incorrect sample")
    total = sum(row["payload"] for row in rows)
    summary = {}
    for e in map(str, EPS):
        payload = sum(r["coverage"][e]["fractional_payload"] for r in rows)
        summary[e] = {
            "fractional_payload": payload,
            "payload_fraction": payload / total,
            "row_fractions": {
                str(w): sum(r["coverage"][e][str(w)] for r in rows)
                * w
                / (n * len(rows))
                for w in WIDTHS
            },
        }
    return {
        "identity": info,
        "settings": cfg,
        "question": a.question,
        "matched_steps": 2,
        "script": digest(Path(__file__)),
        "audit": digest(a.audit),
        "probe": digest(a.probe),
        "build": digest(a.build),
        "packed_payload_128": total,
        "original_packed": archive.packed_bytes,
        "summary": summary,
        "groups": rows,
        "elapsed_s": perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("audit", "probe", "build", "out", "directory"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--extrapolate", action="store_true")
    p.add_argument("--question", type=int, choices=range(len(QUESTIONS)), default=0)
    a = p.parse_args()
    if a.out.exists():
        p.error("Output exists")
    report = run(a)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
