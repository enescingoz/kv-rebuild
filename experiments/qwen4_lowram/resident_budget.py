"""Count text tensors and saved QSA state for the 512K chat comparison."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .history import LAYERS, SIZES, state_path

DATA = Path(__file__).resolve().parents[2] / "runs/qwen4"
N = 524_288


def tensors(path):
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size <= 100_000_000:
            raise ValueError("Invalid safetensors header")
        header = json.loads(f.read(size))
    for key, spec in header.items():
        if key != "__metadata__":
            start, end = spec["data_offsets"]
            yield key, end - start


def estimate(sizes):
    """Logical payload in decimal bytes, before workspaces or allocation padding."""
    weights = sizes["language_model"] + sizes["mtp"]
    cache = N * len(LAYERS) * (sum(SIZES.values()) + 4) + sizes["recurrent"]
    return {
        "prefix": N,
        "tensor_bytes": dict(sizes),
        "weights_bytes": weights,
        "kv_bytes": N * len(LAYERS) * SIZES["kv"],
        "index_bytes": N * len(LAYERS) * (SIZES["index"] + SIZES["pool"]),
        "position_bytes": N * len(LAYERS) * 4,
        "state_bytes": cache,
        "resident_bytes": weights + cache,
        "resident_with_ngram_bytes": weights + sizes["ngram"] + cache,
    }


def measure(model, root):
    hashes = json.loads((DATA / "checkpoint.json").read_bytes())
    sizes = Counter()
    for name, expected in sorted(hashes.items()):
        if not name.endswith(".safetensors"):
            continue
        path = model / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Checkpoint hash mismatch for {name}")
        for key, n in tensors(path):
            if key.startswith(("language_model.", "mtp.")):
                group = "ngram" if ".ngram_embedding." in key else key.split(".")[0]
                sizes[group] += n
    # Only the recurrent cache. The builder also saves a last hidden row.
    states = dict(tensors(state_path(root, N)))
    expected = {
        f"{i}.{j}"
        for i in range(40)
        if i not in LAYERS
        for j in range(4 if i == 1 else 2)
    }
    if states.keys() != expected | {"last"}:
        raise ValueError("Expected all 30 recurrent layers in the snapshot")
    sizes["recurrent"] = sum(states[k] for k in expected)
    return estimate(sizes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(measure(args.model, args.root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
