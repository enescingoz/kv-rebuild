"""Page-exact storage for contiguous BF16 K or V heads, using a local C compiler."""

import ctypes as ct
import struct
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

# Each page holds up to 16,384 positions of one 128-dimensional KV head.
PAGE = 16384 * 128 * 2
LENGTH = struct.Struct("<I")


@lru_cache(maxsize=1)
def codec():
    if sys.byteorder != "little":
        raise RuntimeError("Expected a little-endian host")
    # Build our own source in a private temporary directory. The dynamic loader
    # keeps the open library alive after the temporary file is removed.
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "codec.so"
        src = Path(__file__).resolve().with_name("bf16_codec.c")
        subprocess.run(
            ["cc", "-std=c11", "-O3", "-fPIC", "-shared", str(src), "-o", str(so)],
            check=True,
        )
        lib = ct.CDLL(str(so))
    for func in (lib.bf_pack, lib.bf_unpack):
        func.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
    lib.bf_pack.restype = ct.c_size_t
    lib.bf_unpack.restype = ct.c_int
    return lib


def encode_page(src):
    buf = memoryview(src).cast("B")
    if not 0 < len(buf) <= PAGE or len(buf) % 4:
        raise ValueError("Expected pairs of BF16 values in a page")
    dst = bytearray(len(buf) + 1)
    # Use bytes for arbitrary readonly or unaligned callers.
    width = codec().bf_pack(
        bytes(buf), len(buf) // 2, ct.addressof(ct.c_char.from_buffer(dst)), len(dst)
    )
    if not width:
        raise ValueError("Unable to pack page")
    return memoryview(dst)[:width]


def decode_page(data, target):
    view = memoryview(target).cast("B")
    if not 0 < len(view) <= PAGE or len(view) % 4 or view.readonly:
        raise ValueError("Invalid output page")
    ptr = ct.addressof(ct.c_char.from_buffer(view))
    if (
        ptr % 2
        or not isinstance(data, bytes)
        or not codec().bf_unpack(data, len(data), ptr, len(view) // 2)
    ):
        raise ValueError("Invalid packed page")


def write_head(stream, values):
    """Frame a known-length head. Tensor shapes and hashes live in the manifest."""
    buf = memoryview(values).cast("B")
    start = stream.tell()
    for i in range(0, len(buf), PAGE):
        data = encode_page(buf[i : i + PAGE])
        stream.write(LENGTH.pack(len(data)))
        stream.write(data)
    return stream.tell() - start


def read_head(stream, total_bytes, target):
    """Decode only a prefix, including when it ends inside a page."""
    buf = memoryview(target).cast("B")
    if not 0 < len(buf) <= total_bytes or total_bytes % 4 or len(buf) % 4:
        raise ValueError("Invalid head length")
    read = 0
    for start in range(0, len(buf), PAGE):
        header = stream.read(LENGTH.size)
        if len(header) != LENGTH.size:
            raise ValueError("Missing page header")
        (size,) = LENGTH.unpack(header)
        n = min(total_bytes - start, PAGE)
        if not 0 < size <= n + 1:
            raise ValueError("Invalid compressed length")
        data = stream.read(size)
        if len(data) != size:
            raise ValueError("Truncated page")
        read += LENGTH.size + size
        part = buf[start : start + n]
        if len(part) == n:
            decode_page(data, part)
        else:
            last = bytearray(n)
            decode_page(data, last)
            part[:] = memoryview(last)[: len(part)]
    return read
