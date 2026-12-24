"""Measure where a token dictionary stops predicting exact dense values."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from dense_archive import HEAD_DIM, HEADS, cache_file
from dense_reference import digest, prepare
from native import DEFAULT_MODEL, LAYERS


def duplicates(ids, values):
    """Compare every repeated token to its first occurrence, all heads and channels."""
    if values.ndim != 3 or values.shape[1] != len(ids):
        raise ValueError("Expected head x token x channel")
    _, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
    anchor = first[inverse]
    seen = np.flatnonzero(anchor != np.arange(len(ids)))
    matched = elements = 0
    for j in range(0, len(seen), 2048):
        index = seen[j : j + 2048]
        equal = values[:, index, :] == values[:, anchor[index], :]
        matched += int(equal.all(axis=(0, 2)).sum())
        elements += int(equal.sum())
    return {
        "types": len(first),
        "repeated_tokens": len(seen),
        "identical_vectors": matched,
        "scalars": len(seen) * values.shape[0] * values.shape[2],
        "identical_scalars": elements,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for name in ("reference", "directory", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Use a new report path")
    reference = json.loads(a.reference.read_bytes())
    goal = reference["identity"]
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    tape, ids = prepare(tok, goal["tokens"])

    if sha256(tape.data).hexdigest() != goal["tape_sha256"]:
        p.error("Input mismatch")
    rows = []
    for i in range(LAYERS):
        path = cache_file(a.directory, i, "v")
        if digest(path) != reference["layer_sha256"][i][1]:
            p.error("Dense value file does not match the reference")
        v = np.memmap(path, mode="r", dtype="<u2", shape=(HEADS, len(ids), HEAD_DIM))
        rows.append(duplicates(ids, v))
        del v
    result = {
        "reference_sha256": digest(a.reference),
        "tokens": len(ids),
        "layers": rows,
    }
    with a.out.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print([r["identical_vectors"] for r in rows])


if __name__ == "__main__":
    main()
