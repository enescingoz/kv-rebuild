"""Overlap packed KV validation, last-block replay and a first dense prompt."""

import argparse
import gc
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

from check_seek import N
from cone import Tape
from dense_archive import ForkLayer
from dense_batch import LayerView
from dense_heads import split_step
from dense_reference import BLOCK, CONTEXT, QUESTIONS, digest, identity, raw
from experiment import encode
from full_reference import settings
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS
from packed_archive import FORMAT, HEAD_ROW, MappedArchive, PackedArchive
from packed_kv import codec, read_head
from prefetch_head import PrefetchHead
from staged_dense import head


class CheckedArchive(MappedArchive):
    """Bind validation to the bytes consumed by the decoder in the joined run."""

    def __init__(self, root, report, pool, joined):
        data = (root / "packed.json").read_bytes()
        if sha256(data).hexdigest() != report["manifest_sha256"]:
            raise ValueError("Manifest mismatch")
        manifest = json.loads(data)
        if manifest["format"] != FORMAT or manifest["identity"] != report["identity"]:
            raise ValueError("Unexpected format or identity")
        parts = manifest["segments"]
        if not parts or any(
            not 0 < p["rows"] <= CONTEXT or p["start"] + p["rows"] != r["end"]
            for p, r in zip(parts, report["segments"], strict=True)
        ):
            raise ValueError("Wrong segment boundaries")
        self.files = {}
        self.pool = pool
        self.joined = joined
        PackedArchive.__init__(self, root, report["identity"], parts)
        if self.packed_bytes != report["packed_bytes"]:
            raise ValueError("Wrong payload size")
        if not joined:
            # The separate control assumes the files remain immutable after this scan.
            for _ in pool.map(self.verify, self.files):
                pass
            self.packed_read += self.packed_bytes

    def _check_file(self, path, meta):
        if path.stat().st_size != meta["bytes"] or meta["bytes"] <= 0:
            raise ValueError("Incorrect segment size")
        self.files[path] = (meta["bytes"], meta["sha256"])

    def payload(self, path, check):
        length, expected = self.files[path]
        with path.open("rb") as stream:
            data = stream.read(length + 1)
        if len(data) != length or (check and sha256(data).hexdigest() != expected):
            raise ValueError("Packed segment checksum mismatch")
        return data

    def verify(self, path):
        self.payload(path, True)

    def read_file(self, path, size, target):
        data = self.payload(path, self.joined)
        consumed = read_head(BytesIO(data), size, target)
        if len(target) == size and consumed != len(data):
            raise ValueError("Trailing data")
        return len(data)


class ReplayCheck(PrefetchHead):
    """Compare replayed K and V before a shorter branch replaces historical rows."""

    compared = 0

    def attend(self, q, scale, prefix, tail):
        if prefix < self.live.available:
            end = self.live.available
            if end - prefix != BLOCK:
                raise ValueError("Unexpected replay length")
            h = self.live.head
            for buf, x in zip(self.live.buffers, tail, strict=True):
                saved = buf[prefix * HEAD_ROW : end * HEAD_ROW]
                if saved != raw(x[:, h : h + 1]).tobytes():
                    raise ValueError("Replayed KV differs from stored rows")
                self.compared += len(saved)
        return super().attend(q, scale, prefix, tail)


def trial(args, pool, output, report, tokens, ids, expected, joined):
    gc.collect()
    mx.clear_cache()
    start = perf_counter()
    archive = CheckedArchive(args.directory, report, pool, joined)
    n = archive.size
    view = LayerView(archive, n)
    short = LayerView(archive, n - BLOCK)
    prompt = [ForkLayer(view, i, n) for i in range(LAYERS)]
    check = [ForkLayer(short, i, short.end) for i in range(LAYERS)]
    tail = tokens[-BLOCK:].tolist()
    capacity = n + len(ids) + len(expected) - 1
    with ReplayCheck(capacity, keys_only=n > 16 * CONTEXT) as scratch:

        def run(slab, branches, inputs):
            return split_step(
                args.model, output, slab, branches, inputs, scratch=scratch
            )

        if joined:
            prediction, replay = run(view, [prompt, check], [ids, tail])
        else:
            (replay,) = run(short, [check], [tail])
        if replay != report["segments"][-1]["last"]:
            raise ValueError("Last block did not reproduce")
        if not joined:
            (prediction,) = run(view, [prompt], [ids])
        if scratch.compared != (BLOCK * BYTES_PER_POSITION if joined else 0):
            raise ValueError("Incomplete KV replay check")
        if joined and archive.packed_read != archive.packed_bytes:
            raise ValueError("Expected exactly one packed scan")
        first = perf_counter() - start
        volume = archive.packed_read
        scores = [prediction]
        for _ in expected[1:]:
            scores.extend(run(view, [prompt], [[scores[-1]["token"]]]))
        seconds = perf_counter() - start
        if scores != expected:
            raise ValueError("Prediction, logits or hidden states changed")
        if archive.bytes_read != BYTES_PER_POSITION * (
            n * len(scores) + (0 if joined else short.end)
        ):
            raise ValueError("Unexpected attention read volume")
        return {
            "joined": joined,
            "first_s": first,
            "first_packed_bytes": volume,
            "total_s": seconds,
            "packed_bytes_read": archive.packed_read,
            "replay_kv_bytes_compared": scratch.compared,
            "replay_matched": True,
            "scores": scores,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "build", "reference", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--question", type=int, choices=range(len(QUESTIONS)), default=0)
    p.add_argument("--extrapolate", action="store_true")
    p.add_argument(
        "--order",
        choices=["ABBA", "AB", "BA", "B"],
        default="ABBA",
        help="A separate, B joined",
    )
    args = p.parse_args()
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    config = settings(args.model)
    codec()
    report = json.loads(args.build.read_bytes())
    tape = Tape((args.directory / "history.qbc").read_bytes())
    n = report["tokens_verified"]
    if tape.size != report["target_tokens"] or not BLOCK < n <= min(N, tape.size):
        raise ValueError("Incorrect tape length")
    tokens = tape.read(0, n)
    if n != tape.size:
        tape = Tape.build([tokens])
    info = identity(args.model, tape, tokens)
    prior = json.loads(args.reference.read_bytes())
    branch = prior["branches"][args.question]
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    ids = encode(tok, QUESTIONS[args.question])
    width = len(ids) + args.steps - 1
    if n + width > CONTEXT and not args.extrapolate:
        raise ValueError("Explicit --extrapolate required")
    if (
        info != report["identity"]
        or prior["identity"] != info
        or prior["build_sha256"] != digest(args.build)
        or branch["prefix"] != n
        or branch["question"] != args.question
        or branch["input_tokens"] != len(ids)
        or width > BLOCK
        or not 0 < args.steps <= len(branch["scores"])
    ):
        raise ValueError("History, prompt or reference mismatch")
    expected = branch["scores"][: args.steps]
    output = head(args.model)
    setup = perf_counter() - start
    rows = []
    with ThreadPoolExecutor(4) as pool:
        for code in args.order:
            row = trial(args, pool, output, report, tokens, ids, expected, code == "B")
            rows.append(row)
            print(code, round(row["first_s"], 3), round(row["total_s"], 3), flush=True)
    result = {
        "identity": info,
        "settings": config,
        "extrapolated": n + width > CONTEXT,
        "build_sha256": digest(args.build),
        "reference_sha256": digest(args.reference),
        "question": args.question,
        "input_tokens": len(ids),
        "steps": args.steps,
        "setup_s": setup,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "trials": rows,
    }
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
