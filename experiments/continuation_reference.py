"""Independent continuations after a checked 2M prefix.

Only the immutable history read is shared. Each prompt has a separate stock
Qwen decoder invocation and a private suffix at every layer and position.
These batch times are never used as single-request speed measurements.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from decode_reference import RUNS, STEPS, TOKENS, open_checked
from dense_reference import QUESTIONS, digest, measure, raw
from experiment import encode
from footprint import peak_bytes
from kv_benchmark import SPEED
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS
from staged_dense import decoder, head

PROMPTS = (
    *QUESTIONS,
    "\n# Complete the sequence of months. October, November, December, January,",
)


EXTENDED_PROMPTS = (
    SPEED,
    "\n# Return the nearest endpoint if x lies outside [low, high]. Otherwise return x.\ndef clamp(x, low, high):\n    ",
    "\n# The release archive is named willow-472.tar.\n# Copy the release archive name exactly.\n# The release archive is named",
    "\n# Write the next integers in order.\nvalues = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,",
)
EXTENDED_STEPS = 64

# Fixed before comparing the joint reader and separate passes.
EOS = 151643
REQUEST_STEPS = 16
REQUEST_PROMPTS = (
    SPEED,
    "\n",
    "\ndef add(a, b):\n    return",
    "\n# What is 12 multiplied by 9? Write the number.\n# Answer:",
    "\n# Meeting room: cedar.\n# Repeat the room name.\n# Meeting room:",
    "\n# The bus arrived a few minutes late, so we decided to",
    "\n# Set the timeout to 15 seconds.\n[network]\ntimeout =",
    "\n# Reverse a string using a Python slice, with no loop.\ndef reverse(text):\n    return",
    "\n# The build artifact for Linux is wheels/linux.zip. The build artifact for macOS is wheels/mac.zip.\n# Which artifact is for Linux? Give only the path.\n# Linux:",
)


# Frozen before the second comparison. Use the same anchor and eight
# different prompts, including a six-token prompt at an MLX dispatch boundary.
LONG_REQUEST_STEPS = 32
LONG_REQUEST_PROMPTS = (
    SPEED,
    "Hello",
    "\ndef normalize(value):\n    ",
    "\n# Return the first element if present, otherwise None.\ndef first(items):\n    ",
    "\nA train leaves at 07:15 and arrives at 08:00. In minutes, the trip lasts",
    "\n# Complete the powers of two in Python.\nxs = [1, 2, 4, 8, 16,",
    '\n# Label: velvet-806. Copy the label into the JSON response.\n{"label": "',
    "\nIn the morning she opened the window and heard",
    "\n# Each item in rows has an integer id and a text description. Return the ids of items with nonempty descriptions. Keep the original order and skip missing descriptions.\ndef ids_with_text(rows):\n    result = []\n    for row in rows:\n        ",
)

REQUEST_SUITES = {
    "requests": (REQUEST_PROMPTS, REQUEST_STEPS),
    "requests32": (LONG_REQUEST_PROMPTS, LONG_REQUEST_STEPS),
}


class PrivateTail:
    """Append only this prompt's suffix. Nothing after offset is visible."""

    def __init__(self, n):
        self.prefix = self.offset = n
        self.pieces = []

    def update_and_fetch(self, k, v):
        self.pieces.append((raw(k).copy(), raw(v).copy()))
        self.offset += k.shape[2]
        if self.offset > self.work[0].shape[2]:
            raise ValueError("Suffix outside workspace")
        for j, arr in enumerate(self.work):
            buf = np.asarray(arr)
            at = self.prefix
            for piece in self.pieces:
                chunk = piece[j]
                buf[:, :, at : at + chunk.shape[2]] = chunk
                at += chunk.shape[2]
            if at != self.offset:
                raise ValueError("Missing suffix rows")
        return tuple(a[:, :, : self.offset].view(mx.bfloat16) for a in self.work)


def advance(archive, cache, inputs):
    states = []
    output = head(DEFAULT_MODEL)
    for ids in inputs:
        states.append(output.embed_tokens(mx.array(ids, mx.int32)[None]))
    mx.eval(states)
    length = max(c[0].offset + len(ids) for c, ids in zip(cache, inputs, strict=True))
    work = [mx.zeros((1, 2, length, 128), mx.uint16) for _ in range(2)]
    mx.eval(work)
    for l in range(LAYERS):
        for h in (0, 1):
            bufs = [
                memoryview(np.asarray(a)[0, h, : archive.size]).cast("B") for a in work
            ]
            archive.read_pair(l, h, *bufs)
        block = decoder(DEFAULT_MODEL, l)
        for j, ids in enumerate(inputs):
            c = cache[j][l]
            c.work = work
            states[j] = block(
                states[j], mask="causal" if len(ids) > 1 else None, cache=c
            )
            mx.eval(states[j])
            mx.synchronize()
            del c.work
        del block, bufs
    return [measure(output, output.norm(h)) for h in states]


def audit(result, source):
    if (
        result["identity"] != source["identity"]
        or result["build_sha256"] != source["build_sha256"]
    ):
        raise ValueError("Prior control identity mismatch")
    if len(result["cases"]) != len(PROMPTS) or len(source["branches"]) != len(
        QUESTIONS
    ):
        raise ValueError("Missing prompts")
    for i, ref in enumerate(source["branches"]):
        if (
            ref["question"] != i
            or ref["prefix"] != TOKENS
            or len(ref["scores"]) != 4
            or result["cases"][i]["scores"][:4] != ref["scores"]
        ):
            raise ValueError(f"Prior control mismatch at prompt {i}")


def audit_extended(report, anchor):
    if any(
        report[k] != anchor[k]
        for k in ("identity", "build_sha256", "manifest_sha256", "packed_bytes")
    ):
        raise ValueError("Mismatched immutable prefix")
    cases = report["cases"]
    if (
        len(cases) != len(EXTENDED_PROMPTS)
        or [c["prompt"] for c in cases] != list(range(len(EXTENDED_PROMPTS)))
        or any(len(c["scores"]) != EXTENDED_STEPS for c in cases)
    ):
        raise ValueError("Missing continuations")
    first = cases[0]
    if (
        any(first[k] != anchor[k] for k in ("prompt_sha256", "prompt_tokens"))
        or first["scores"][:STEPS] != anchor["scores"]
    ):
        raise ValueError("Mismatch with independent two-head anchor")


def audit_requests(report, anchor, *, suite="requests"):
    """Every request ends at its first stop or the fixed length cap."""
    prompts, steps = REQUEST_SUITES[suite]
    if any(
        report[k] != anchor[k]
        for k in ("identity", "build_sha256", "manifest_sha256", "packed_bytes")
    ):
        raise ValueError("Different prefix for stopped requests")
    cases = report["cases"]
    if (
        report["steps"] != steps
        or report["stop_id"] != EOS
        or len(cases) != len(prompts)
    ):
        raise ValueError("Unexpected stop policy or prompt count")
    for i, c in enumerate(cases):
        rows = c["scores"]
        if (
            c["prompt"] != i
            or not 1 <= len(rows) <= steps
            or any(r["token"] == EOS for r in rows[:-1])
            or len(rows) < steps
            and rows[-1]["token"] != EOS
        ):
            raise ValueError("Unverified or incomplete request")
    first = cases[0]
    if (
        any(first[k] != anchor[k] for k in ("prompt_sha256", "prompt_tokens"))
        or first["scores"] != anchor["scores"][: len(first["scores"])]
    ):
        raise ValueError("Different anchor on stopped requests")
    active = [
        [j for j, c in enumerate(cases) if len(c["scores"]) > i]
        for i in range(max(len(c["scores"]) for c in cases))
    ]
    if (
        report["active"] != active
        or report["packed_read"] != len(active) * report["packed_bytes"]
        or report["decoded_bytes"] != len(active) * TOKENS * BYTES_PER_POSITION
    ):
        raise ValueError("Inconsistent independent scan ledger")


def record(directory, out, *, extended=False, requests=False, requests32=False):
    if sum((requests, requests32, extended)) > 1:
        raise ValueError("Select one suite")
    suite = "requests32" if requests32 else "requests"
    requests = requests or requests32
    if requests:
        prompts, steps = REQUEST_SUITES[suite]
    else:
        steps = EXTENDED_STEPS if extended else STEPS
        prompts = EXTENDED_PROMPTS if extended else PROMPTS
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    mx.set_cache_limit(8 << 20)
    with ThreadPoolExecutor(4) as pool:
        _, a, r = open_checked(directory, pool)
        del r["prompt_tokens"], r["prompt_sha256"]
        tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
        queries = [encode(tok, p) for p in prompts]
        if any(not ids or len(ids) + steps - 1 > 512 for ids in queries):
            raise ValueError("Empty or oversized prompt")
        cases = [
            {
                "prompt": i,
                "prompt_tokens": len(q),
                "prompt_sha256": sha256(
                    np.asarray(q, dtype="<u4").tobytes()
                ).hexdigest(),
                "scores": [],
            }
            for i, q in enumerate(queries)
        ]
        r.update(method="stock_independent_suffixes", cases=cases, elapsed_s=[])
        if extended or requests:
            r["steps"] = steps
        if requests:
            if tok.token_to_id("<|endoftext|>") != EOS:
                raise ValueError("Different end token")
            r.update(method="stock_independent_active_suffixes", active=[], stop_id=EOS)
        live = list(range(len(queries)))
        caches = [[PrivateTail(a.size) for _ in range(LAYERS)] for __ in queries]
        print("opened", round(r["open_s"], 2), flush=True)
        t = perf_counter()
        for j in range(steps):
            if requests:
                r["active"].append(live)
            row = advance(a, [caches[i] for i in live], [queries[i] for i in live])
            for i, score in zip(live, row, strict=True):
                queries[i] = [score["token"]]
                cases[i]["scores"].append(score)
            r["elapsed_s"].append(perf_counter() - t)
            print(j + 1, round(r["elapsed_s"][-1], 3), peak_bytes(), flush=True)
            if requests:
                live = [i for i in live if queries[i] != [EOS]]
                if not live:
                    break
        scans = len(r["elapsed_s"])
        if (
            a.packed_read != a.packed_bytes * scans
            or a.bytes_read != TOKENS * scans * BYTES_PER_POSITION
        ):
            raise ValueError("Reference scan volume mismatch")
        r.update(
            packed_read=a.packed_read,
            decoded_bytes=a.bytes_read,
            peak_bytes=peak_bytes(),
        )
        if extended or requests:
            src = RUNS / f"dynamic/reference-{TOKENS}.json"
            anchor = json.loads(src.read_bytes())
            if requests:
                audit_requests(r, anchor, suite=suite)
            else:
                audit_extended(r, anchor)
            r["anchor_sha256"] = digest(src)
        else:
            src = RUNS / f"research/audit-{TOKENS}.json"
            audit(r, json.loads(src.read_bytes()))
            r["audit_sha256"] = digest(src)
    with out.open("x") as f:
        json.dump(r, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    suite = p.add_mutually_exclusive_group()
    suite.add_argument(
        "--requests",
        action="store_true",
        help="One anchor and eight new prompts until EOS or 16 predictions",
    )
    suite.add_argument(
        "--requests32",
        action="store_true",
        help="A second set of eight prompts and the anchor, through EOS or 32 predictions",
    )
    suite.add_argument(
        "--extended",
        action="store_true",
        help="64 positions on one existing prompt and three new ones",
    )
    args = p.parse_args()
    record(
        args.directory,
        args.output,
        extended=args.extended,
        requests=args.requests,
        requests32=args.requests32,
    )
