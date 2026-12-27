"""Independent 32-step controls after a checked 2M prefix.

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
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS
from staged_dense import decoder, head

PROMPTS = (
    *QUESTIONS,
    "\n# Complete the sequence of months. October, November, December, January,",
)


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


def record(directory, out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    mx.set_cache_limit(8 << 20)
    with ThreadPoolExecutor(4) as pool:
        _, a, r = open_checked(directory, pool)
        del r["prompt_tokens"], r["prompt_sha256"]
        tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
        queries = [encode(tok, p) for p in PROMPTS]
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
        caches = [[PrivateTail(a.size) for _ in range(LAYERS)] for __ in queries]
        print("opened", round(r["open_s"], 2), flush=True)
        t = perf_counter()
        for j in range(STEPS):
            row = advance(a, caches, queries)
            queries = [[s["token"]] for s in row]
            for case, score in zip(cases, row, strict=True):
                case["scores"].append(score)
            r["elapsed_s"].append(perf_counter() - t)
            print(j + 1, round(r["elapsed_s"][-1], 3), peak_bytes(), flush=True)
        if (
            a.packed_read != a.packed_bytes * STEPS
            or a.bytes_read != TOKENS * STEPS * BYTES_PER_POSITION
        ):
            raise ValueError("Reference scan volume mismatch")
        r.update(
            packed_read=a.packed_read,
            decoded_bytes=a.bytes_read,
            peak_bytes=peak_bytes(),
        )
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
    args = p.parse_args()
    record(args.directory, args.output)
