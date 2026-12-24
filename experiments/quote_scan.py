"""Return only text shared by every exact token match in one permitted interval.

There is no model prefill or persistent index. The archive is decoded once in
page order. A short or conflicting occurrence limits every returned continuation.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cone import PAGE, VOCAB, Tape


@dataclass(frozen=True)
class Match:
    occurrences: int
    first: int | None
    continuation: tuple[int, ...]


def key(ids):
    array = np.asarray(ids)
    if (
        array.ndim != 1
        or array.dtype.kind not in "iu"
        or not 1 <= array.size <= PAGE
        or array.min() < 0
        or array.max() >= VOCAB
    ):
        raise ValueError("Expected 1 to 65536 valid token IDs")
    return tuple(map(int, array))


def scan(tape, cues, limit, *, start, stop):
    """Search a single authorized range [start,stop). Never cross its end."""
    if not (
        type(start) is type(stop) is type(limit) is int
        and 0 <= start < stop <= tape.size
        and 0 < limit <= PAGE
    ):
        raise ValueError("Invalid scope or continuation limit")
    root = {}
    names = [key(row) for row in cues]
    if not names:
        raise ValueError("Expected a nonempty query batch")
    for name in names:
        node = root
        for value in name:
            node = node.setdefault(value, {})
        node[None] = name
    found = {name: Match(0, None, ()) for name in names}
    overlap = max(map(len, names)) + limit - 1
    carry = []
    base = start

    def record(name, pos, tail):
        old = found[name]
        keep = tuple(tail)
        if old.occurrences:
            n = 0
            for a, b in zip(old.continuation, keep, strict=False):
                if a != b:
                    break
                n += 1
            keep = keep[:n]
        found[name] = Match(
            old.occurrences + 1, pos if old.first is None else old.first, keep
        )

    cursor = start
    while cursor < stop:
        end = min(stop, (cursor // PAGE + 1) * PAGE)
        buf = carry + tape.read(cursor, end).tolist()
        ready = len(buf) if end == stop else max(0, len(buf) - overlap)
        for i in range(ready):
            node = root.get(buf[i])
            if not node:
                continue
            j = i + 1
            while node:
                if None in node:
                    record(node[None], base + i, buf[j : j + limit])
                if j == len(buf):
                    break
                node = node.get(buf[j])
                j += 1
        carry = buf[ready:]
        base += ready
        cursor = end
    return [found[name] for name in names]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tape", type=Path, required=True)
    p.add_argument(
        "--cues", type=Path, required=True, help="JSON array of token ID arrays"
    )
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--stop", type=int, required=True)
    p.add_argument("--limit", type=int, default=32)
    args = p.parse_args()
    result = scan(
        Tape(args.tape.read_bytes()),
        json.loads(args.cues.read_bytes()),
        args.limit,
        start=args.start,
        stop=args.stop,
    )
    for item in result:
        print(
            json.dumps(
                {
                    "occurrences": item.occurrences,
                    "first": item.first,
                    "continuation": item.continuation,
                }
            )
        )
