"""Persist the immutable proposal sample. Verifiers never read this file.

The sample contains actual historical rows. Treat it as private as the
archive. It contains no continuation, user query or verification result.
"""

import os
import tempfile
from hashlib import sha256

import mlx.core as mx
import numpy as np

from dense_reference import digest
from live_kv import LiveRows
from native import LAYERS


def labels(archive, ids, rank):
    signature = getattr(archive, "manifest_sha256", None)
    return {
        "format": "historical-pilot-v1",
        "manifest": signature or digest(archive.root / "manifest.json"),
        "input": sha256(np.asarray(ids, "<u4").tobytes()).hexdigest(),
        "sample_rows": str(rank),
    }


def _digest(tensors):
    check = sha256()
    for key, tensor in sorted(tensors.items()):
        check.update(key.encode())
        check.update(memoryview(tensor.view(mx.uint8)).cast("B"))
    return check.hexdigest()


def save(path, key, bank, base):
    """Publish a complete, private file without replacing an existing one."""
    if path.suffix != ".safetensors":
        raise ValueError("Use a .safetensors file for a private pilot")
    tensors = {}
    for layer in range(1, LAYERS):
        for name, a in zip("kvb", bank[layer], strict=True):
            tensors[name + str(layer)] = a
        p = np.stack([base[layer, h][0] for h in (0, 1)])
        tensors[f"p{layer}"] = mx.array(p, mx.int32)
    checksum = _digest(tensors)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix) as f:
        mx.save_safetensors(f.name, tensors, {**key, "content": checksum})
        os.link(f.name, path)
    return checksum


def load(path, key, n, rank):
    """Reject a wrong archive, shape, sample order, bias or damaged payload."""
    if path.suffix != ".safetensors":
        raise ValueError("Use a .safetensors file for a private pilot")
    tensors, meta = mx.load(path, return_metadata=True)
    checksum = meta.pop("content", None)
    if meta != key or len(tensors) != (LAYERS - 1) * 4:
        raise ValueError("Wrong archive or pilot configuration")
    sample = sha256()
    bank = [None]
    tracker = LiveRows(n)
    for layer in range(1, LAYERS):
        rows = min(n, rank * (2 if layer < 8 else 1))
        if not all(x + str(layer) in tensors for x in "kvbp"):
            raise ValueError("Missing pilot tensors")
        k, v, b, p = (tensors[x + str(layer)] for x in "kvbp")
        if not (
            k.shape == v.shape == (1, 2, rows, 128)
            and k.dtype == v.dtype == mx.bfloat16
            and b.shape == (1, 2, rows)
            and b.dtype == mx.float32
            and p.shape == (2, rows)
            and p.dtype == mx.int32
        ):
            raise ValueError("Incorrect proposal dimensions")
        bank.append((k, v, b))
        for head in (0, 1):
            tracker.remember(layer, head, p[head], b[0, head])
            positions, bias = tracker.base[layer, head]
            if not np.isfinite(bias).all() or np.any(bias < 0):
                raise ValueError("Invalid proposal bias")
            sample.update(positions.astype("<i4").tobytes())
    if checksum != _digest(tensors):
        raise ValueError("Mismatch in saved pilot contents")
    return bank, tracker.base, sample.hexdigest(), checksum
