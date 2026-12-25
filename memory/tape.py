"""Lossless random-access token tape, derived from the KV Rebuild tape format.

The codec keeps every token ID exactly.  Pages that compress with BZip2 are
stored compressed; incompressible pages use a fixed base-V packing.  Each page
has a CRC32 checksum and the archive header is validated on open.

This module deliberately uses only the Python standard library so the memory
layer can be installed without MLX or a model runtime.
"""

from __future__ import annotations

import bz2
import struct
import sys
import zlib
from array import array
from dataclasses import dataclass

VOCAB = 151936  # Qwen2.5 embedding rows, including reserved rows
PAGE = 65536
GROUP = 256
DIGITS = ((VOCAB**GROUP - 1).bit_length() + 7) // 8
HEADER = struct.Struct("<4sII")
ENTRY = struct.Struct("<III")  # offset, stored bytes, CRC32 of raw uint32 IDs
MAGIC = b"QBC1"


def _pack(ids):
    out = bytearray()
    for off in range(0, len(ids), GROUP):
        acc = 0
        for x in ids[off : off + GROUP]:
            acc = acc * VOCAB + int(x)
        out.extend(acc.to_bytes(DIGITS, "little"))
    return bytes(out)


def _unpack(raw, n):
    if len(raw) != ((n + GROUP - 1) // GROUP) * DIGITS:
        raise ValueError("Invalid base-V page")
    out = []
    for j in range(0, len(raw), DIGITS):
        acc = int.from_bytes(raw[j : j + DIGITS], "little")
        start = (j // DIGITS) * GROUP
        end = min(n, start + GROUP)
        vals = [0] * (end - start)
        for k in range(end - start - 1, -1, -1):
            acc, vals[k] = divmod(acc, VOCAB)
        if acc:
            raise ValueError("Out-of-range group")
        out.extend(vals)
    return out


def _u32_bytes(ids):
    a = array("I", (int(x) for x in ids))
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


@dataclass(frozen=True)
class Tape:
    data: bytes

    def __post_init__(self):
        if len(self.data) < HEADER.size:
            raise ValueError("Truncated header")
        magic, n, count = HEADER.unpack_from(self.data)
        if magic != MAGIC or not n or count != (n + PAGE - 1) // PAGE:
            raise ValueError("Bad tape header")
        end = HEADER.size + count * ENTRY.size
        for i in range(count):
            offset, size, _ = self._entry(i)
            if offset != end or size < 2:
                raise ValueError("Invalid page table")
            end += size
        if end != len(self.data):
            raise ValueError("Unexpected tape length")

    @property
    def size(self):
        return HEADER.unpack_from(self.data)[1]

    @classmethod
    def build(cls, ids):
        """Pack token IDs into one immutable tape.  Never drops tokens."""
        ids = [int(x) for x in ids]
        if not ids:
            raise ValueError("Empty input")
        if min(ids) < 0 or max(ids) >= VOCAB:
            raise ValueError("Expected valid Qwen token IDs")
        parts = []
        checks = []
        n = 0
        for start in range(0, len(ids), PAGE):
            page = ids[start : start + PAGE]
            n += len(page)
            plain = b"".join(x.to_bytes(3, "little") for x in page)
            compressed = bz2.compress(plain, compresslevel=2)
            bound = ((len(page) + GROUP - 1) // GROUP) * DIGITS
            parts.append(b"B" + compressed if len(compressed) < bound else b"V" + _pack(page))
            checks.append(zlib.crc32(_u32_bytes(page)))
        header = bytearray(HEADER.pack(MAGIC, n, len(parts)))
        offset = HEADER.size + len(parts) * ENTRY.size
        for part, check in zip(parts, checks, strict=True):
            header.extend(ENTRY.pack(offset, len(part), check))
            offset += len(part)
        return cls(bytes(header) + b"".join(parts))

    def _entry(self, i):
        return ENTRY.unpack_from(self.data, HEADER.size + i * ENTRY.size)

    def _page(self, i):
        off, size, check = self._entry(i)
        mode, payload = self.data[off : off + 1], self.data[off + 1 : off + size]
        n = min(PAGE, self.size - PAGE * i)
        if mode == b"B":
            decoder = bz2.BZ2Decompressor()
            raw = decoder.decompress(payload, max_length=3 * n + 1)
            if len(raw) != 3 * n or not decoder.eof or decoder.unused_data:
                raise ValueError("Invalid BZip2 page")
            vals = [int.from_bytes(raw[j : j + 3], "little") for j in range(0, 3 * n, 3)]
        elif mode == b"V":
            vals = _unpack(payload, n)
        else:
            raise ValueError("Unknown encoding")
        if zlib.crc32(_u32_bytes(vals)) != check or max(vals) >= VOCAB:
            raise ValueError("Tape checksum mismatch")
        return vals

    def decode_all(self):
        out = []
        for i in range((self.size + PAGE - 1) // PAGE):
            out.extend(self._page(i))
        return out

    def page(self, index):
        """Return IDs for one page, or a range if index is a slice."""
        count = (self.size + PAGE - 1) // PAGE
        if isinstance(index, slice):
            a, b, step = index.indices(count)
            out = []
            for i in range(a, b, step):
                out.extend(self._page(i))
            return out
        if index < 0:
            index += count
        if not 0 <= index < count:
            raise IndexError(index)
        return self._page(index)

    def verify(self):
        """Decode every page, checking CRCs and token bounds.  Returns size."""
        decoded = self.decode_all()
        if len(decoded) != self.size:
            raise ValueError("Tape length mismatch")
        return len(decoded)

    def __len__(self):
        return self.size
