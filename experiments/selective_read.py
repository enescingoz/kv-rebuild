"""Skip compressed disk pages selected by per-coordinate key extrema.

This is a lossy candidate evaluated against a separately computed dense audit.
The original packed archive stays untouched. A temporary secondary layout is
built on the first read, reused across requests and removed on exit.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from cone import Tape
from dense_archive import ForkLayer
from dense_batch import LayerView
from dense_heads import split_step
from dense_reference import CONTEXT, QUESTIONS, digest, identity
from experiment import encode
from first_reply import CheckedArchive
from full_reference import settings
from gapped_pages import box
from joined_batch import verify
from native import DEFAULT_MODEL, LAYERS
from packed_kv import codec, decode_page, encode_page
from page_effect import PAGE, floats
from staged_dense import head
from unified_head import UnifiedHead

INDEXED = (0, 3, 9, 13, 18, 19)
WIDTH = 128
BYTES = PAGE * WIDTH * 2
META = np.dtype(
    [
        ("pos", "<u8"),
        ("k", "<u4"),
        ("v", "<u4"),
        ("hash", "V32"),
        ("box", "<u2", (2, WIDTH)),
    ]
)


def expand(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def install(path, k, v):
    """Build a trusted in-memory directory while recoding verified BF16 bytes."""
    if len(k) != len(v) or not len(k) or len(k) % BYTES:
        raise ValueError("Incomplete KV pages")
    meta = np.zeros(len(k) // BYTES, dtype=META)
    data = np.frombuffer(k, dtype="<u2").reshape(-1, WIDTH)
    lo, hi = box(expand(data))
    for j, arr in enumerate((lo, hi)):
        meta["box"][:, j, :] = (arr.view(np.uint32) >> 16).astype(np.uint16)
    with path.open("xb") as out:
        for i, entry in enumerate(meta):
            a = i * BYTES
            b = a + BYTES
            first = encode_page(k[a:b])
            second = encode_page(v[a:b])
            blob = bytes(first) + bytes(second)
            entry["pos"] = out.tell()
            entry["k"] = len(first)
            entry["v"] = len(second)
            entry["hash"] = sha256(blob).digest()
            out.write(blob)
    return meta


def fetch(stream, meta, index, k, v):
    entry = meta[index]
    size = int(entry["k"]) + int(entry["v"])
    data = os.pread(stream.fileno(), size, int(entry["pos"]))
    if len(data) != size or sha256(data).digest() != entry["hash"].tobytes():
        raise ValueError("Bad compressed page")
    a = index * BYTES
    b = a + BYTES
    decode_page(data[: int(entry["k"])], k[a:b])
    decode_page(data[int(entry["k"]) :], v[a:b])
    return size


def restore(path, meta, k, v, q, suffix, scale, gap):
    """Read only seeds, an optional sentinel and all other retained pages."""
    if (
        len(k) != len(v)
        or len(k) != len(meta) * BYTES
        or not len(meta)
        or not np.isfinite(gap)
        or gap <= 0
        or not scale > 0
    ):
        raise ValueError("Invalid selective input")
    limits = expand(meta["box"])
    upper = (
        limits[:, 1] @ np.maximum(q, 0).T + limits[:, 0] @ np.minimum(q, 0).T
    ) * scale
    seeds = np.unique(np.r_[0, len(meta) - 1, upper.argmax(0)])
    loaded = np.zeros(len(meta), dtype=bool)
    key = np.frombuffer(k, dtype="<u2").reshape(len(meta), PAGE, WIDTH)
    value = np.frombuffer(v, dtype="<u2").reshape(key.shape)
    consumed = 0
    with path.open("rb", buffering=0) as stream:
        for idx in seeds:
            consumed += fetch(stream, meta, int(idx), k, v)
            loaded[idx] = True
        fixed = expand(key[seeds].reshape(-1, WIDTH))
        base = np.maximum((fixed @ q.T).max(0), (suffix @ q.T).max(0)) * scale
        if not np.isfinite(base).all() or not np.isfinite(upper).all():
            raise ValueError("Nonfinite score")
        omit = (base - upper).min(1) > gap
        omit[loaded] = False
        anchor = int(omit.argmax())
        omit[anchor] = False
        for idx in np.flatnonzero(~loaded & ~omit):
            consumed += fetch(stream, meta, int(idx), k, v)
    if omit.any():
        key[omit] = key[anchor, 0].copy()
        value[omit] = 0
    return consumed, int(omit.sum())


class Workspace:
    def __init__(self, capacity, folder, gap):
        self.live = UnifiedHead(capacity)
        self.folder = folder
        self.gap = gap
        self.metadata = {}
        self.written = 0
        self.install_s = 0
        self.count = 0
        self.read = 0
        self.skipped = 0
        self.visited = 0
        self.pending = None

    def load(self, archive, layer, head, prefix):
        if (
            self.pending
            or self.count % (2 * LAYERS) != layer * 2 + head
            or prefix != archive.size
        ):
            raise ValueError("Need a single ordered branch")
        self.count += 1
        n = prefix * WIDTH * 2
        path = self.folder / f"{layer}-{head}.pages"
        if layer in INDEXED and self.decode:
            self.pending = path, head, prefix
            return
        self.live.load(archive, layer, head, prefix)
        if layer in INDEXED and path not in self.metadata:
            start = perf_counter()
            self.metadata[path] = install(path, *(b[:n] for b in self.live.buffers))
            self.written += path.stat().st_size
            self.install_s += perf_counter() - start

    def attend(self, q, scale, prefix, tail):
        if self.pending:
            path, head, n = self.pending
            if n != prefix or q.shape[2] != 1:
                raise ValueError("Only single-token decode is eligible")
            a = n * WIDTH * 2
            k, v = (b[:a] for b in self.live.buffers)
            read, omitted = restore(
                path,
                self.metadata[path],
                k,
                v,
                floats(q)[0, :, 0],
                floats(tail[0])[0, head],
                float(scale),
                self.gap,
            )
            self.skipped += omitted
            self.visited += len(self.metadata[path])
            self.read += read
            self.live.head = head
            self.live.available = n
            self.pending = None
        return self.live.attend(q, scale, prefix, tail)


def run(a):
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    cfg = settings(a.model)
    codec()
    build = json.loads(a.build.read_bytes())
    tape = Tape((a.directory / "history.qbc").read_bytes())
    n = build["tokens_verified"]
    ids = tape.read(0, n)
    info = identity(a.model, tape if n == tape.size else Tape.build([ids]), ids)
    if info != build["identity"] or not 2048 <= n <= 524288 or n % PAGE:
        raise ValueError("Invalid build or context")
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    prompts = [encode(tok, q) for q in QUESTIONS]
    cap = n + max(map(len, prompts)) + 3
    if cap > CONTEXT and not a.extrapolate:
        raise ValueError("Explicit extrapolation required")
    output = head(a.model)
    trials = []
    rows = []
    with TemporaryDirectory(dir=a.out.parent) as tmp, ThreadPoolExecutor(4) as pool:
        archive = CheckedArchive(a.directory, build, pool, True)
        view = LayerView(archive, n)
        ws = Workspace(cap, Path(tmp), a.gap)
        for j, question in enumerate(prompts):
            cache = [ForkLayer(view, i, n) for i in range(LAYERS)]
            inputs = question
            scores = []
            for step in range(4):
                before = archive.packed_read + ws.read
                skipped = ws.skipped
                clock = perf_counter()
                ws.decode = step > 0
                result = split_step(
                    a.model, output, view, [cache], [inputs], scratch=ws
                )[0]
                scores.append(result)
                inputs = [result["token"]]
                used = archive.packed_read + ws.read - before
                if (step == 0 and used != archive.packed_bytes) or ws.pending:
                    raise ValueError("Incomplete pass")
                trials.append(
                    {
                        "prompt": j,
                        "step": step,
                        "s": perf_counter() - clock,
                        "bytes": used,
                        "skipped": ws.skipped - skipped,
                    }
                )
                print(j, step, used, ws.skipped - skipped, flush=True)
            rows.append(
                {
                    "question": j,
                    "prefix": n,
                    "input_tokens": len(question),
                    "scores": scores,
                }
            )
        actual = archive.packed_read + ws.read
        if (
            actual != sum(t["bytes"] for t in trials)
            or ws.count != len(trials) * LAYERS * 2
        ):
            raise ValueError("Byte or head count discrepancy")
        costs = {
            "packed_bytes": archive.packed_bytes,
            "dense_payload_for_same_calls": len(trials) * archive.packed_bytes,
            "index_bytes": sum(m.nbytes for m in ws.metadata.values()),
            "extra_disk_bytes": ws.written,
            "index_build_s": ws.install_s,
            "original_read": archive.packed_read,
            "secondary_read": ws.read,
            "total_read": actual,
            "indexed_page_visits": ws.visited,
            "skipped": ws.skipped,
        }
    audit = json.loads(a.audit.read_bytes())
    base = json.loads(a.probe.read_bytes())
    if digest(a.probe) != audit["probe_sha256"]:
        raise ValueError("Wrong control")
    control = [
        {k: r[k] for k in ("question", "prefix", "input_tokens", "scores")}
        for r in base["branches"]
    ]
    verify(audit, build, digest(a.build), info, cfg, control)
    pairs = [
        (x, y)
        for r, s in zip(rows, control, strict=True)
        for x, y in zip(r["scores"], s["scores"], strict=True)
    ]
    if rows == control:
        verify(audit, build, digest(a.build), info, cfg, rows)
    return {
        "identity": info,
        "context": cfg,
        "gap": a.gap,
        "page": PAGE,
        "layers": INDEXED,
        "script": digest(Path(__file__)),
        "audit": digest(a.audit),
        "build": digest(a.build),
        "probe": digest(a.probe),
        "costs": costs,
        "trials": trials,
        "scores_matched": sum(x == y for x, y in pairs),
        "tokens_matched": sum(x["token"] == y["token"] for x, y in pairs),
        "predictions": rows,
        "seconds": perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("build", "directory", "probe", "audit", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--gap", type=float, default=8.0)
    p.add_argument("--extrapolate", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("New report path required")
    res = run(a)
    with a.out.open("x") as f:
        json.dump(res, f, indent=2)
        f.write("\n")
