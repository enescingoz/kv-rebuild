"""Immutable, independently decodable segments of a dense BF16 prompt."""

import argparse
import json
from concurrent.futures import wait
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from packed_kv import PAGE, codec, map_head, read_head, write_head

# Two heads, 128 BF16 values per row, stored separately for K and V.
HEAD_ROW = 128 * 2
LAYERS = 28
FORMAT = "qwen2-segmented-bf16-v1"


def file_hash(path):
    with path.open("rb") as stream:
        h = sha256()
        while block := stream.read(PAGE):
            h.update(block)
    return h.hexdigest()


def segment_path(root, start, layer, head, key):
    return root / f"{start:08d}-{layer:02d}-{head}-{key}.kvp"


def write_segment(path, buf):
    """Write a new segment and verify every decoded bit before recording it."""
    buf = memoryview(buf).cast("B")
    if not len(buf) or len(buf) % HEAD_ROW:
        raise ValueError("Invalid segment geometry")
    tmp = path.with_suffix(".kvp.partial")
    if path.exists():
        raise FileExistsError(path)
    with tmp.open("wb") as f:
        size = write_head(f, buf)
    with tmp.open("rb") as f:
        for i in range(0, len(buf), PAGE):
            expected = buf[i : i + PAGE]
            decoded = bytearray(len(expected))
            read_head(f, len(decoded), decoded)
            if decoded != expected:
                raise ValueError("Decoded KV differs from input")
        if f.read(1):
            raise ValueError("Trailing data")
    tmp.replace(path)
    return {"bytes": size, "sha256": file_hash(path)}


class PackedArchive:
    """Validate immutable files once. Work in units of one KV head at query time."""

    def __init__(self, root, identity, segments=None):
        self.root = root
        if segments is None:
            manifest = json.loads((root / "packed.json").read_bytes())
            if manifest["format"] != FORMAT or manifest["identity"] != identity:
                raise ValueError("Wrong packed archive")
            segments = manifest["segments"]
        self.segments = segments
        self.size = 0
        self.bytes_read = 0
        self.packed_read = 0
        self.packed_bytes = 0
        for part in self.segments:
            if (
                part["start"] != self.size
                or part["rows"] <= 0
                or len(part["layers"]) != LAYERS
            ):
                raise ValueError("Incomplete segments")
            for layer, entries in enumerate(part["layers"]):
                for head in range(2):
                    for key in ("k", "v"):
                        meta = entries[f"{head}{key}"]
                        path = segment_path(root, self.size, layer, head, key)
                        if (
                            path.stat().st_size != meta["bytes"]
                            or file_hash(path) != meta["sha256"]
                        ):
                            raise ValueError("Packed segment checksum mismatch")
                        self.packed_bytes += meta["bytes"]
            self.size += part["rows"]
        if identity is not None and self.size != identity["tokens"]:
            raise ValueError("Wrong archive length")
        codec()

    def read_head_into(self, layer, head, key, target):
        consumed = self.decode(layer, head, key, target)
        self.bytes_read += memoryview(target).nbytes
        self.packed_read += consumed

    def decode(self, layer, head, key, target):
        buf = memoryview(target).cast("B")
        if (
            not 0 < len(buf) <= self.size * HEAD_ROW
            or len(buf) % HEAD_ROW
            or not 0 <= layer < LAYERS
            or head not in (0, 1)
            or key not in ("k", "v")
        ):
            raise ValueError("Invalid prefix")
        count = 0
        for part in self.segments:
            start = part["start"] * HEAD_ROW
            if start >= len(buf):
                break
            n = part["rows"] * HEAD_ROW
            path = segment_path(self.root, part["start"], layer, head, key)
            with path.open("rb") as f:
                count += read_head(f, n, buf[start : start + n])
        return count


class ParallelArchive(PackedArchive):
    """One CPU task per independent K/V file. Only the caller updates counters."""

    def __init__(self, root, identity, pool):
        super().__init__(root, identity)
        self.pool = pool

    def read_pair(self, layer, head, keys, values):
        first = self.pool.submit(self.decode, layer, head, "k", keys)
        try:
            v = self.decode(layer, head, "v", values)
        finally:
            # Never leave a writer in flight, even on a truncated V file.
            k = first.result()
        self.bytes_read += memoryview(keys).nbytes + memoryview(values).nbytes
        self.packed_read += k + v


class MappedArchive(ParallelArchive):
    """Give each worker disjoint rows. Synchronize even on a decode error."""

    read_file = staticmethod(map_head)

    def read_pair(self, layer, head, keys, values):
        self._read(layer, head, (("k", keys), ("v", values)))

    def read_head_into(self, layer, head, key, target):
        if key not in ("k", "v"):
            raise ValueError("Expected a key or value component")
        self._read(layer, head, ((key, target),))

    def _read(self, layer, head, components):
        n = memoryview(components[0][1]).nbytes
        if (
            not 0 < n <= self.size * HEAD_ROW
            or n % HEAD_ROW
            or any(n != memoryview(buf).nbytes for _, buf in components)
            or not 0 <= layer < LAYERS
            or head not in (0, 1)
        ):
            raise ValueError("Invalid paired read geometry")
        tasks = []
        try:
            for segment in self.segments:
                start = segment["start"] * HEAD_ROW
                size = segment["rows"] * HEAD_ROW
                if start >= n:
                    break
                for key, buf in components:
                    path = segment_path(self.root, segment["start"], layer, head, key)
                    target = memoryview(buf).cast("B")[start : start + size]
                    tasks.append(self.pool.submit(self.read_file, path, size, target))
        finally:
            wait(tasks)
        self.packed_read += sum(t.result() for t in tasks)
        self.bytes_read += len(components) * n


class UncachedArchive(MappedArchive):
    """Read into private buffers with a per-descriptor macOS cache hint."""

    @staticmethod
    def read_file(path, size, target):
        import fcntl

        if not hasattr(fcntl, "F_NOCACHE"):
            raise ValueError("This system lacks F_NOCACHE")
        with path.open("rb") as stream:
            fcntl.fcntl(stream, fcntl.F_NOCACHE, 1)
            return read_head(stream, size, target)


def convert(root, reference, directory):
    """Control experiment on a native-length stock-verified dense cache."""
    raw = json.loads((root / "manifest.json").read_bytes())
    ref = json.loads(reference.read_bytes())
    if (
        raw["identity"] != ref["identity"]
        or raw["layer_sha256"] != ref["layer_sha256"]
        or len(raw["layer_sha256"]) != LAYERS
    ):
        raise ValueError("Use a stock-verified dense archive")
    n = raw["identity"]["tokens"]
    directory.mkdir(mode=0o700)
    codec()
    part = {"start": 0, "rows": n, "layers": []}
    start = perf_counter()
    for layer, hashes in enumerate(ref["layer_sha256"]):
        entries = {}
        for key, expected in zip(("k", "v"), hashes, strict=True):
            src = root / f"{layer:02d}.{key}.bf16"
            hasher = sha256()
            with src.open("rb") as f:
                for head in range(2):
                    values = f.read(n * HEAD_ROW)
                    if len(values) != n * HEAD_ROW:
                        raise ValueError("Truncated dense archive")
                    hasher.update(values)
                    out = segment_path(directory, 0, layer, head, key)
                    entries[f"{head}{key}"] = write_segment(out, values)
                if f.read(1) or hasher.hexdigest() != expected:
                    raise ValueError("Input cache differs from reference")
        part["layers"].append(entries)
    built = perf_counter() - start
    manifest = {"format": FORMAT, "identity": raw["identity"], "segments": [part]}
    path = directory / "packed.json"
    path.write_text(json.dumps(manifest, sort_keys=True))
    store = PackedArchive(directory, raw["identity"])
    buf = bytearray(n * HEAD_ROW)
    hashes = []
    start = perf_counter()
    for layer in range(LAYERS):
        pair = []
        for key in ("k", "v"):
            h = sha256()
            for head in range(2):
                store.read_head_into(layer, head, key, buf)
                h.update(buf)
            pair.append(h.hexdigest())
        hashes.append(pair)
    if hashes != ref["layer_sha256"]:
        raise ValueError("Reopened cache differs from stock")
    return {
        "identity": raw["identity"],
        "reference_sha256": file_hash(reference),
        "layer_sha256": hashes,
        "decoded_bytes": store.bytes_read,
        "payload_bytes": store.packed_bytes,
        "manifest_bytes": path.stat().st_size,
        "build_and_verify_s": built,
        "reopen_decode_and_hash_s": perf_counter() - start,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("reference", "input", "directory", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Choose a new output path")
    result = convert(args.input, args.reference, args.directory)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["decoded_bytes"], result["payload_bytes"], result["manifest_bytes"])
