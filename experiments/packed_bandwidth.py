"""Separate the cost of moving and unpacking dense KV from model computation.

The optional macOS F_NOCACHE hint is per read-only descriptor. This experiment
does not evict system caches, change computer settings or require the model.
"""

import argparse
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from packed_archive import (
    HEAD_ROW,
    LAYERS,
    MappedArchive,
    ParallelArchive,
    file_hash,
    segment_path,
)
from packed_kv import PAGE


def scan(files, size, uncached):
    buf = bytearray(PAGE)
    total = 0
    start = perf_counter()
    for path in files:
        with path.open("rb", buffering=0) as stream:
            if uncached:
                fcntl.fcntl(stream, fcntl.F_NOCACHE, 1)
            while count := stream.readinto(buf):
                total += count
    elapsed = perf_counter() - start
    if total != size:
        raise ValueError("Incomplete scan")
    return elapsed


def decode(store, layer_hashes, parallel, check=False):
    n = store.size * HEAD_ROW
    pair = bytearray(n), bytearray(n)
    start = perf_counter()
    before = store.packed_read
    for i in range(LAYERS):
        hashes = [sha256(), sha256()]
        for h in (0, 1):
            if parallel:
                store.read_pair(i, h, *pair)
            else:
                for k, buf in zip(("k", "v"), pair, strict=True):
                    store.read_head_into(i, h, k, buf)
            if check:
                for hash_, buf in zip(hashes, pair, strict=True):
                    hash_.update(buf)
        if check and [x.hexdigest() for x in hashes] != layer_hashes[i]:
            raise ValueError(f"Mismatch decoding layer {i}")
    elapsed = perf_counter() - start
    if store.packed_read - before != store.packed_bytes:
        raise ValueError("Incorrect packed read volume")
    return elapsed


def run(args):
    build = json.loads(args.build.read_bytes())
    sigs = [layer["kv_sha256"] for layer in build["segments"][-1]["layers"]]
    if file_hash(args.directory / "packed.json") != build["manifest_sha256"]:
        raise ValueError("Expected the original manifest")
    with ThreadPoolExecutor(4 if args.mapped else 1) as pool:
        start = perf_counter()
        loader = MappedArchive if args.mapped else ParallelArchive
        store = loader(args.directory, build["identity"], pool)
        opened = perf_counter() - start
        files = [
            segment_path(args.directory, part["start"], i, h, k)
            for i in range(LAYERS)
            for h in (0, 1)
            for k in ("k", "v")
            for part in store.segments
        ]
        modes = {
            "read": lambda: scan(files, store.packed_bytes, False),
            "decode": lambda: decode(store, sigs, False),
            "parallel_decode": lambda: decode(store, sigs, True),
        }
        if args.mapped:
            modes["mapped_decode"] = modes.pop("parallel_decode")
        if args.nocache:
            modes["read_nocache"] = lambda: scan(files, store.packed_bytes, True)
        checks = [
            decode(store, sigs, parallel, check=True) for parallel in (False, True)
        ]
        rounds = []
        names = list(modes)
        for _ in range(args.rounds):
            row = {k: modes[k]() for k in names}
            print(row, flush=True)
            rounds.append(row)
            names = names[1:] + names[:1]
        return {
            "build_sha256": file_hash(args.build),
            "tokens": store.size,
            "payload_bytes": store.packed_bytes,
            "unpacked_bytes": store.size * HEAD_ROW * 4 * LAYERS,
            "files": len(files),
            "open_and_check_s": opened,
            "layers_verified": len(sigs),
            "decode_and_hash_s": checks,
            "rounds_s": rounds,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "build", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--nocache", action="store_true")
    p.add_argument("--mapped", action="store_true")
    a = p.parse_args()
    if a.nocache and not hasattr(fcntl, "F_NOCACHE"):
        p.error("This system lacks F_NOCACHE")
    if not 1 <= a.rounds <= 10 or a.out.exists() or not a.out.parent.is_dir():
        p.error("Use 1 to 10 rounds and a new output file")
    report = run(a)
    with a.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
