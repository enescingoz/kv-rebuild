"""Lookup exact fixed-width token keys on a sealed tape without model prefill."""

import argparse
import json
import random
import struct
import zlib
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

import readback as r
from compare_lookups import fresh
from cone import PAGE, VOCAB, Tape
from experiment import encode

SEED = 0x58355FC  # Published revision. Independent of readback.SEED.


def key_bytes(ids):
    values = np.asarray(ids)
    if (
        values.ndim != 1
        or values.dtype.kind not in "iu"
        or not 0 < len(values) <= PAGE
        or values.min() < 0
        or values.max() >= VOCAB
    ):
        raise ValueError("Invalid token key")
    return values.astype("<u4", copy=False).tobytes()


class OffsetIndex:
    """Sorted (CRC32 of key, token offset) pairs. Always confirm the actual IDs."""

    def __init__(self, tape, prefix, width, data=None):
        self.tape = tape
        self.size = tape.size
        self.prefix = key_bytes(prefix)
        if not len(prefix) <= width <= PAGE:
            raise ValueError("Invalid key width")
        self.width = width
        header = (
            struct.pack("<4sII", b"IDX1", len(prefix), width)
            + self.prefix
            + sha256(tape.data).digest()
        )
        if data is None:
            entries = []
            for start in range(0, tape.size, PAGE):
                # Read the overlap but only emit offsets owned by this page.
                page = tape.read(start, min(start + PAGE + width - 1, tape.size))
                for j in (
                    np.flatnonzero(page[: len(page) - width + 1] == prefix[0])
                    if len(page) >= width
                    else ()
                ):
                    key = page[j : j + width].tobytes()
                    if key.startswith(self.prefix):
                        entries.append((zlib.crc32(key) << 32) | (start + int(j)))
            payload = header + np.asarray(sorted(entries), dtype="<u8").tobytes()
            data = payload + sha256(payload).digest()
        if (
            not data.startswith(header)
            or len(data) < len(header) + 32
            or (len(data) - len(header) - 32) % 8
            or sha256(data[:-32]).digest() != data[-32:]
        ):
            raise ValueError("Corrupt index or wrong archive/key schema")
        self.data = data
        self.entries = np.frombuffer(
            data,
            dtype="<u8",
            offset=len(header),
            count=(len(data) - len(header) - 32) // 8,
        )

    def read(self, start, stop):
        return self.tape.read(start, stop)

    def find(self, ids):
        key = key_bytes(ids)
        if len(ids) != self.width or not key.startswith(self.prefix):
            raise ValueError("Key outside the indexed schema")
        lower = zlib.crc32(key) << 32
        first = self.entries.searchsorted(np.uint64(lower))
        for entry in self.entries[first:]:
            fingerprint, offset = divmod(int(entry), 1 << 32)
            if fingerprint != lower >> 32:
                break
            if self.read(offset, offset + self.width).tobytes() == key:
                yield offset


def fixture(tok, n):
    # Only the fixture builder sees this plain source buffer. Discard it before indexing.
    ids = np.empty(n, dtype="<u4")
    p = 0
    for chunk in r.source(tok, "python", n):
        ids[p : p + len(chunk)] = chunk
        p += len(chunk)
    if p != n:
        raise RuntimeError("Unexpected input length")
    for start, record, *_ in r.questions(tok, SEED, n):
        ids[start : start + len(record)] = record
    return Tape.build([ids]), sha256(ids).hexdigest()


def times(seconds):
    return {
        f"p{q}_ms": round(float(np.percentile(seconds, q)) * 1000, 4) for q in (50, 95)
    }


def retrieve(tok, index, jobs, scans):
    indexed, linear, failures = [], [], []
    for i, (start, record, key, *_) in enumerate(jobs):
        needle = encode(tok, " " + key)
        # Evaluate the same queries in alternating order for the scan subset.
        readers = [(index, indexed)]
        if i < scans:
            readers.append((index.tape, linear))
        for reader, timings in readers[:: (-1 if i % 2 else 1)]:
            t = perf_counter()
            matches = list(reader.find(needle))
            timings.append(perf_counter() - t)
            if reader is index:
                found = matches
            else:
                baseline = matches
        expected = start + next(
            j for j in range(len(record)) if record[j : j + len(needle)] == needle
        )
        if found != [expected] or (i < scans and found != baseline):
            failures.append(
                {
                    "key": key,
                    "expected": expected,
                    "found": found,
                    "scan": baseline if i < scans else None,
                }
            )
    result = dict(
        asked=len(jobs),
        correct=len(jobs) - len(failures),
        failures=failures,
        **times(indexed),
    )
    if scans:
        result["paired"] = {
            "queries": scans,
            "indexed": times(indexed[:scans]),
            "scan": times(linear),
        }
    return result


def answer(path, index, jobs, pairs):
    import mlx.core as mx

    mx.set_cache_limit(64 << 20)
    model, tok = r.load_model(path)
    rows = {"reread": [], "rebuild": []}
    for i, (_, _, key, kind, expected) in enumerate(jobs):
        methods = [("reread", fresh)]
        if i < pairs:
            methods.append(("rebuild", r.window))
        for name, method in methods[:: (-1 if i % 2 else 1)]:
            row = r.ask(model, tok, index, key, kind, build_window=method)
            r.grade(row, expected)
            rows[name].append(row)
    return {
        name: dict(
            asked=len(pred),
            correct=sum(p["correct"] for p in pred),
            **times([p["total_seconds"] for p in pred]),
            predictions=pred,
        )
        for name, pred in rows.items()
        if pred
    }


def sample_info(jobs):
    path = Path(__file__).resolve().parents[1] / "runs" / "readback.json"
    published = {p["key"] for p in json.loads(path.read_text())["predictions"]}
    overlap = published.intersection(key for _, _, key, _, _ in jobs)
    return {
        "fields": dict(Counter(kind for _, _, _, kind, _ in jobs)),
        "published_keys": len(published),
        "published_overlap": sorted(overlap),
    }


def run(args):
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    t = perf_counter()
    tape, digest = fixture(tok, args.tokens)
    packed = perf_counter()
    prefix = encode(tok, " job ZX")
    width = len(encode(tok, " job ZX000000"))
    data = OffsetIndex(tape, prefix, width).data
    built = perf_counter()
    index = OffsetIndex(tape, prefix, width, data)
    reopened = perf_counter()
    if sha256(tape.read(0, tape.size)).hexdigest() != digest:
        raise RuntimeError("Token digest mismatch")
    checksum = sha256(tape.data).hexdigest()
    jobs = random.Random(int(checksum, 16)).sample(
        list(r.questions(tok, SEED, tape.size)), args.sample
    )
    sample = sample_info(jobs)
    if tape.size == r.N and args.sample == 1024 and sample["published_overlap"]:
        raise RuntimeError(
            "Expected 1,024 fresh keys, found overlap with published lookup"
        )
    result = {
        "tokens": tape.size,
        "sample": sample,
        "seed": SEED,
        "records": tape.size // 1024,
        "token_sha256": digest,
        "tape_sha256": checksum,
        "index_sha256": sha256(data).hexdigest(),
        "tape_bytes": len(tape.data),
        "index_bytes": len(data),
        "tape_plus_index_bytes": len(tape.data) + len(data),
        "fixture_seconds": packed - t,
        "index_seconds": built - packed,
        "reopen_seconds": reopened - built,
        "retrieval": retrieve(tok, index, jobs, args.scan),
    }
    print(result, flush=True)
    if args.answers:
        result["answers"] = answer(args.model, index, jobs[: args.answers], args.pairs)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=r.DEFAULT_MODEL)
    p.add_argument("--tokens", type=int, default=r.N)
    p.add_argument("--sample", type=int, default=1024)
    p.add_argument("--scan", type=int, default=16)
    p.add_argument("--answers", type=int, default=0)
    p.add_argument("--pairs", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if (
        args.tokens % 1024
        or not 1 <= args.sample <= args.tokens // 1024 <= r.N // 1024
        or not 0 <= args.scan <= args.sample
        or not 0 <= args.pairs <= args.answers <= args.sample
    ):
        p.error(
            "Use 1024-token increments. Keep pairs <= answers <= sample and scan <= sample"
        )
    if args.out.exists():
        p.error("Choose an unused output file")
    result = run(args)
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
