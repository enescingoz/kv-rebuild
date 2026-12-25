"""Independently decode the fixed Python tape without importing MLX or the writer."""

import argparse
import bz2
import json
import struct
import zlib
from hashlib import sha256
from importlib.metadata import distribution, version
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from attention_evidence import BASE, FULL, NATIVE, PREFIXES, RUNS
from dense_run import STAGED, digest, read

HEADER = struct.Struct("<4sII")
ENTRY = struct.Struct("<III")
PAGE = 65536


def decode(data, total):
    """The published input consists entirely of complete bzip2 pages."""
    if (
        total <= 0
        or total % PAGE
        or len(data) < HEADER.size + ENTRY.size * (total // PAGE)
        or HEADER.unpack_from(data) != (b"QBC1", total, total // PAGE)
    ):
        raise ValueError("Wrong dense tape length or format")
    start = HEADER.size + ENTRY.size * (total // PAGE)
    ids = np.zeros(total, dtype="<u4")
    for i, page in enumerate(ids.reshape(-1, PAGE)):
        offset, size, crc = ENTRY.unpack_from(data, HEADER.size + i * ENTRY.size)
        if (
            offset != start
            or size < 2
            or start + size > len(data)
            or data[start : start + 1] != b"B"
        ):
            raise ValueError(f"Bad bzip2 page entry {i}")
        reader = bz2.BZ2Decompressor()
        plain = reader.decompress(
            data[start + 1 : start + size], max_length=3 * PAGE + 1
        )
        if not reader.eof or reader.unused_data or len(plain) != 3 * PAGE:
            raise ValueError(f"Invalid page payload {i}")
        page.view("u1").reshape(-1, 4)[:, :3] = np.frombuffer(plain, "u1").reshape(
            -1, 3
        )
        if zlib.crc32(page) != crc:
            raise ValueError(f"Checksum mismatch at page {i}")
        start += size
    if start != len(data):
        raise ValueError("Unexpected bytes after final page")
    return ids


def prefix_record(data, ids, n):
    """Rebase the page offsets for a shorter, page-aligned tape without re-encoding."""
    if n % PAGE or not 0 < n <= len(ids):
        raise ValueError("Invalid prefix boundary")
    pages = n // PAGE
    header = bytearray(HEADER.pack(b"QBC1", n, pages))
    extra = ENTRY.size * ((len(ids) - n) // PAGE)
    for i in range(pages):
        offset, length, crc = ENTRY.unpack_from(data, HEADER.size + i * ENTRY.size)
        header.extend(ENTRY.pack(offset - extra, length, crc))
    tape = header + data[len(header) + extra : offset + length]
    return len(tape), sha256(ids[:n]).hexdigest(), sha256(tape).hexdigest()


def compare(ids, source):
    offset = 0
    for files, block in enumerate(source, 1):
        width = min(len(block), len(ids) - offset)
        if not np.array_equal(ids[offset : offset + width], block[:width]):
            raise ValueError(f"Source mismatch in file {files} starting at ID {offset}")
        offset += width
        if offset == len(ids):
            return files
    raise ValueError("Source ended before the tape")


def verify(tape, tokenizer):
    data = tape.read_bytes()
    ids = decode(data, FULL)
    tok = Tokenizer.from_file(str(tokenizer))
    package = Path(distribution("transformers").locate_file("transformers"))
    source = (
        tok.encode(f.read_text(encoding="utf-8"), add_special_tokens=False).ids
        for f in sorted(package.rglob("*.py"))
    )
    files = compare(ids, source)
    controls = {}
    for path in (RUNS / "overnight/native-reference.json", STAGED):
        info = read(path)["identity"]
        controls[info["tokens"]] = (
            info["tape_bytes"],
            info["input_sha256"],
            info["tape_sha256"],
        )
    if sorted(controls) != [NATIVE, BASE]:
        raise ValueError("Missing native or staged input")
    records = []
    for n, expected in sorted({**controls, **PREFIXES}.items()):
        actual = prefix_record(data, ids, n)
        if actual != expected:
            raise ValueError(f"Different input fingerprint at {n}")
        records.append(
            {
                "tokens": n,
                "tape_bytes": actual[0],
                "input_sha256": actual[1],
                "tape_sha256": actual[2],
            }
        )
    if digest(tape) != records[-1]["tape_sha256"]:
        raise ValueError("Token archive changed during verification")
    return {
        "method": "independent_python_tape_decode",
        "script_sha256": digest(Path(__file__)),
        "tokenizer_sha256": digest(tokenizer),
        "transformers": version("transformers"),
        "tokenizers": version("tokenizers"),
        "files_tokenized": files,
        "pages_checked": len(ids) // PAGE,
        "matched_ids": len(ids),
        "prefixes": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path.home() / "models/Qwen2.5-1.5B/tokenizer.json",
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = verify(a.directory / "history.qbc", a.tokenizer)
    with a.out.open("x") as stream:
        print(json.dumps(report, indent=2), file=stream)
    print(report["matched_ids"], "IDs matched in order")
