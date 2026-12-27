"""Append-only BF16 archives and lossless token records for the Qwen4 experiment."""

import hashlib
import json
import os
import tempfile
import zlib
from pathlib import Path

import numpy as np

from .corpus import MAX_PREFIX, SEED

WIDTH = 4
KV_SHAPE = (2, 2, WIDTH, 256)
BLOCK_BYTES = 8192
LAYERS = range(3, 40, 4)
SIZES = {"kv": 2048, "index": 256, "pool": 64}
CHUNK = 2048


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replace(path, data):
    path = Path(path)
    # A predictable sidecar could overwrite an existing notes.txt.tmp.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def save_json(path, item):
    replace(path, (json.dumps(item, indent=2, sort_keys=True) + "\n").encode())


def tokens(root, ids, *, document=None):
    """Persist the actual prefix only. A digest covers the original uint32 bytes."""
    ids = np.ascontiguousarray(ids, dtype="<u4")
    if ids.ndim != 1 or not 0 < len(ids) <= MAX_PREFIX or int(ids.max()) >= 248320:
        raise ValueError("Invalid Qwen4 tape")
    data = zlib.compress(ids.tobytes(), level=6)
    dest = Path(root) / f"ids-{len(ids)}.zlib"
    result = {"sha256": sha(ids), "count": len(ids), "bytes": len(data), "seed": SEED}
    if document is not None:
        result.pop("seed")
        result["document"] = document
    if dest.exists():
        if dest.read_bytes() != data:
            raise ValueError("Conflicting history at same length")
    else:
        replace(dest, data)
    restored = read_tokens(root, result)
    if not np.array_equal(ids, restored):
        raise RuntimeError("Token round trip failed")
    return result


def read_tokens(root, record):
    n = record["count"]
    if not 0 < n <= MAX_PREFIX:
        raise ValueError("Invalid token count")
    data = (Path(root) / f"ids-{n}.zlib").read_bytes()
    decomp = zlib.decompressobj()
    buf = decomp.decompress(data, n * 4 + 1)
    if (
        not decomp.eof
        or decomp.unused_data
        or len(buf) != 4 * n
        or len(data) != record["bytes"]
        or sha(buf) != record["sha256"]
    ):
        raise ValueError("Token history failed verification")
    return np.frombuffer(buf, dtype="<u4")


def path_for(root, i, kind):
    return Path(root) / f"layer-{i:02d}.{kind}.bf16"


def append(root, i, kind, start, end, parts):
    """Write within the uncommitted suffix. Never replace the committed prefix."""
    size = SIZES[kind]
    file = path_for(root, i, kind)
    hash_ = hashlib.sha256()
    with file.open("r+b" if file.exists() else "x+b") as f:
        if os.fstat(f.fileno()).st_size < start * size:
            raise ValueError("Missing prefix")
        f.seek(start * size)
        for part in parts:
            data = np.ascontiguousarray(part, dtype="<u2")
            hash_.update(data)
            f.write(data)
        if f.tell() != end * size:
            raise ValueError("Partial layer payload")
        f.truncate()
        f.flush()
        os.fsync(f.fileno())
    return hash_.hexdigest()


def check_span(root, i, kind, start, end, expected):
    size = SIZES[kind]
    h = hashlib.sha256()
    with path_for(root, i, kind).open("rb") as f:
        f.seek(start * size)
        remaining = (end - start) * size
        while remaining:
            data = f.read(min(remaining, 8 << 20))
            if not data:
                raise ValueError("Truncated history")
            h.update(data)
            remaining -= len(data)
    if h.hexdigest() != expected:
        raise ValueError(f"Corrupt {kind} at layer {i} from {start} to {end}")


def packed(k, v):
    # Each 8 KiB unit is one selectable group of four positions, K then V.
    def group(x):
        if x.shape[:2] != (1, 2) or x.shape[-1] != 256 or x.shape[2] % WIDTH:
            raise ValueError("Bad KV shape")
        return x.reshape(2, -1, WIDTH, 256).transpose(1, 0, 2, 3)

    return np.stack([group(k), group(v)], axis=1)


def unpack(blocks, k, v):
    for i, a in enumerate([k, v]):
        a.reshape(2, -1, WIDTH, 256)[:] = blocks[:, i].transpose(1, 0, 2, 3)


def read_blocks(f, n):
    data = np.fromfile(f, dtype="<u2", count=n * BLOCK_BYTES // 2)
    return data.reshape(n, *KV_SHAPE)


def restore_kv(root, layer, k, v, length):
    with path_for(root, layer, "kv").open("rb") as f:
        for a in range(0, length, 8192):
            b = min(a + 8192, length)
            unpack(read_blocks(f, (b - a) // 4), k[:, :, a:b], v[:, :, a:b])


def report_path(root, n):
    return Path(root) / f"checkpoint-{n}.json"


def state_path(root, n):
    return Path(root) / f"recurrent-{n}.safetensors"


def previous(root):
    return max(
        (int(p.stem.split("-")[-1]) for p in Path(root).glob("checkpoint-*.json")),
        default=0,
    )


def read_report(root, n):
    report = json.loads(report_path(root, n).read_bytes())
    if report["end"] != n or not 0 <= report["start"] < n or report["chunk"] != CHUNK:
        raise ValueError("Invalid checkpoint")
    return report
