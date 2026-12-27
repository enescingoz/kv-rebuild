"""Prepare and recover an exact UTF-8 document as a Qwen4 chat prefix."""

import argparse
import os
from pathlib import Path

import numpy as np

from .corpus import MAX_PREFIX, START, encoder
from .history import previous, read_report, read_tokens, sha


def encode_document(enc, data):
    """No Unicode normalization, newline translation or special-token parsing."""
    ids = enc.encode_ordinary(data.decode("utf-8"))
    if enc.decode_bytes(ids) != data:
        raise ValueError("The tokenizer did not preserve the file")
    # Only the framing gets line breaks. The original document is a precise
    # subrange of the archived IDs. QSA persists four-token blocks.
    pad = (-(len(START) + len(ids))) % 4
    if enc.encode_ordinary("\n") != [198]:
        raise ValueError("Unexpected newline token")
    n = len(START) + len(ids) + pad
    if not 4096 <= n <= MAX_PREFIX:
        raise ValueError(
            f"File and chat framing need {n:,} tokens. Saved prefixes support "
            f"4,096 to {MAX_PREFIX:,}. No input was truncated."
        )
    tape = np.array(START + ids + [198] * pad, dtype="<u4")
    meta = {
        "bytes": len(data),
        "sha256": sha(data),
        "tokens": len(ids),
        "separator_tokens": pad,
        "positions": n,
        "tape_sha256": sha(tape),
    }
    return tape, meta


def decode_document(enc, tape, meta):
    start = len(START)
    count = meta["tokens"]
    pad = meta["separator_tokens"]
    if (
        type(count) is not int
        or count < 1
        or type(pad) is not int
        or pad not in range(4)
        or start + count + pad != len(tape)
        or len(tape) != meta["positions"]
        or len(tape) % 4
        or tape[:start].tolist() != START
        or tape[start + count :].tolist() != [198] * pad
        or sha(tape) != meta["tape_sha256"]
    ):
        raise ValueError("Invalid document boundaries or token digest")
    data = enc.decode_bytes(tape[start : start + count].tolist())
    if len(data) != meta["bytes"] or sha(data) != meta["sha256"]:
        raise ValueError("Document recovery failed")
    return data


def completed(root, *, at=None):
    """Reject incomplete document builds and stale checkpoint selections."""
    end = previous(root)
    if not end:
        raise ValueError("No checkpoint found")
    record = read_report(root, end)["tokens"]
    meta = record.get("document")
    if meta is None:
        return None
    if (
        end != meta["positions"]
        or record["count"] != end
        or record["sha256"] != meta["tape_sha256"]
    ):
        raise ValueError("Incomplete document. Resume the build with the original file")
    if at is not None and at != end:
        raise ValueError("For a document, omit --at to use the entire file")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, help="Restore the original file to a new path"
    )
    args = parser.parse_args()
    os.umask(0o077)
    record = completed(args.root)
    if record is None:
        parser.error("This checkpoint does not contain a document")
    data = decode_document(
        encoder(args.model), read_tokens(args.root, record), record["document"]
    )
    if args.output:
        with args.output.open("xb") as dest:
            dest.write(data)
    print(
        f"Verified {len(data):,} original bytes and {record['count']:,} framed tokens"
    )


if __name__ == "__main__":
    main()
