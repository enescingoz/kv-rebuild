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


def read_range(stream, total_bytes, offset, target):
    """Read a BF16 interval. Skip page payloads outside the interval with seek."""
    buf = memoryview(target).cast("B")
    end = offset + len(buf)
    if (
        offset < 0
        or not len(buf)
        or end > total_bytes
        or total_bytes % 4
        or offset % 4
        or len(buf) % 4
    ):
        raise ValueError("Invalid sparse interval")
    read = 0
    for start in range(0, end, PAGE):
        header = stream.read(LENGTH.size)
        if len(header) != LENGTH.size:
            raise ValueError("Missing page header")
        (size,) = LENGTH.unpack(header)
        n = min(total_bytes - start, PAGE)
        if not 0 < size <= n + 1:
            raise ValueError("Invalid compressed length")
        read += LENGTH.size
        if start + n <= offset:
            stream.seek(size, 1)
            continue
        data = stream.read(size)
        if len(data) != size:
            raise ValueError("Truncated sparse page")
        read += size
        page = bytearray(n)
        decode_page(data, page)
        lo = max(start, offset)
        hi = min(end, start + n)
        buf[lo - offset : hi - offset] = memoryview(page)[lo - start : hi - start]
    return read


def map_head(path, total_bytes, target):
    """Read immutable private segments through a temporary copy-on-write mapping.

    The file is opened read-only. ACCESS_COPY permits a ctypes buffer address.
    The decoder never writes to the map. Keep the entire mapping alive until
    every pointer into it has gone out of scope.
    """
    import mmap

    buf = memoryview(target).cast("B")
    if (
        buf.readonly
        or not 0 < len(buf) <= total_bytes
        or total_bytes % 4
        or len(buf) % 4
    ):
        raise ValueError("Invalid mapped output")
    cursor = 0
    with (
        path.open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as blob,
    ):
        for offset in range(0, len(buf), PAGE):
            n = min(PAGE, total_bytes - offset)
            if cursor + LENGTH.size > len(blob):
                raise ValueError("Missing page header")
            (size,) = LENGTH.unpack_from(blob, cursor)
            cursor += LENGTH.size
            if not 0 < size <= n + 1 or cursor + size > len(blob):
                raise ValueError("Invalid mapped page")
            part = buf[offset : offset + n]
            dest = part if len(part) == n else bytearray(n)
            ptr = ct.addressof(ct.c_uint8.from_buffer(dest))
            src = ct.addressof(ct.c_uint8.from_buffer(blob, cursor))
            if ptr % 2 or not codec().bf_unpack(src, size, ptr, n // 2):
                raise ValueError("Invalid compressed content")
            if len(part) != n:
                part[:] = memoryview(dest)[: len(part)]
            cursor += size
        if len(buf) == total_bytes and cursor != len(blob):
            raise ValueError("Trailing content in mapped file")
    return cursor
