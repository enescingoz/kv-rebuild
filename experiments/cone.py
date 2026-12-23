"""Random access to the exact KV of a local, block-causal Qwen stream.

The backing data are recoverable IDs. A seek pays for a bounded recomputation.
This is a different attention graph from a full causal transformer.
"""

import bz2
import struct
import zlib
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from native import LAYERS, SINK, State, forward
from pages import STEP, TAIL

VOCAB = 151936  # Model embedding rows, including reserved rows
PAGE = 65536
GROUP = 256
DIGITS = ((VOCAB**GROUP - 1).bit_length() + 7) // 8
HEADER = struct.Struct("<4sII")
ENTRY = struct.Struct("<III")  # offset, stored bytes, CRC32 of uncompressed uint32
MAGIC = b"QBC1"


def _pack(ids):
    # Base-VOCAB packing is a fixed upper bound even on incompressible input.
    out = bytearray()
    for off in range(0, len(ids), GROUP):
        acc = 0
        for x in ids[off : off + GROUP].tolist():
            acc = acc * VOCAB + x
        out.extend(acc.to_bytes(DIGITS, "little"))
    return bytes(out)


def _unpack(raw, n):
    if len(raw) != ((n + GROUP - 1) // GROUP) * DIGITS:
        raise ValueError("Invalid base-V page")
    out = np.empty(n, dtype="<u4")
    for j in range(0, len(raw), DIGITS):
        acc = int.from_bytes(raw[j : j + DIGITS], "little")
        start = (j // DIGITS) * GROUP
        for k in range(min(n, start + GROUP) - 1, start - 1, -1):
            acc, out[k] = divmod(acc, VOCAB)
        if acc:
            raise ValueError("Out-of-range group")
    return out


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
    def build(cls, chunks):
        """Pack one page at a time. Never truncate to meet a byte target."""
        buf = np.empty(PAGE, dtype="<u4")
        parts = []
        checks = []
        n = used = 0

        def flush(ids):
            plain = ids.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
            compressed = bz2.compress(plain, compresslevel=2)
            bound = ((len(ids) + GROUP - 1) // GROUP) * DIGITS
            parts.append(
                b"B" + compressed if len(compressed) < bound else b"V" + _pack(ids)
            )
            checks.append(zlib.crc32(ids))

        for chunk in chunks:
            values = np.asarray(chunk)
            if (
                values.ndim != 1
                or values.dtype.kind not in "iu"
                or (values.size and (values.min() < 0 or values.max() >= VOCAB))
            ):
                raise ValueError("Expected valid model IDs")
            n += len(values)
            while len(values):
                m = min(len(values), PAGE - used)
                buf[used : used + m] = values[:m]
                used += m
                values = values[m:]
                if used == PAGE:
                    flush(buf)
                    used = 0
        if used:
            flush(buf[:used])
        if not n:
            raise ValueError("Empty input")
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
            ids = np.zeros(n, dtype="<u4")
            ids.view(np.uint8).reshape(n, 4)[:, :3] = np.frombuffer(
                raw, np.uint8
            ).reshape(n, 3)
        elif mode == b"V":
            ids = _unpack(payload, n)
        else:
            raise ValueError("Unknown encoding")
        if zlib.crc32(ids) != check or ids.max() >= VOCAB:
            raise ValueError("Invalid token data")
        return ids

    def read(self, start, stop):
        """Read an exact half-open range, decompressing only overlapping pages."""
        if not 0 <= start <= stop <= self.size:
            raise IndexError("Invalid token range")
        ids = np.empty(stop - start, dtype="<u4")
        for i in range(start // PAGE, (stop + PAGE - 1) // PAGE):
            base = i * PAGE
            lo, hi = max(start, base), min(stop, base + PAGE)
            ids[lo - start : hi - start] = self._page(i)[lo - base : hi - base]
        return ids

    def find(self, ids):
        """Yield every exact token subsequence offset, even across page boundaries."""
        if not 0 < len(ids) <= PAGE or any(not 0 <= x < VOCAB for x in ids):
            raise ValueError("Expected one to 65536 valid IDs")
        needle = np.asarray(ids, dtype="<u4").tobytes()
        tail = b""
        for i in range((self.size + PAGE - 1) // PAGE):
            base = i * PAGE - len(tail) // 4
            raw = tail + self._page(i).tobytes()
            pos = raw.find(needle)
            while pos >= 0:
                if pos % 4 == 0:
                    yield base + pos // 4
                pos = raw.find(needle, pos + 1)
            tail = raw[len(raw) - len(needle) + 4 :]


def carry(state):
    out = state.gather(np.r_[0:SINK, state.size - TAIL : state.size])
    mx.eval(out.kv)
    return out


def _frontier(model, past, sinks, ids, depth, *, async_submit=False):
    """Grow the exact layer frontier by one. Never approximate missing context."""
    x = model.embed_tokens(mx.array(ids, dtype=mx.int32)[None])
    pairs = []
    for i in range(depth):
        layer = model.layers[i]
        attn = layer.self_attn
        z = layer.input_layernorm(x)
        k = attn.k_proj(z).reshape(1, STEP, 2, 128).transpose(0, 2, 1, 3)
        v = attn.v_proj(z).reshape(1, STEP, 2, 128).transpose(0, 2, 1, 3)
        sk, sv = sinks.kv[i]
        pairs.append(
            (
                mx.concatenate([sk, k[:, :, -TAIL:]], axis=2),
                mx.concatenate([sv, v[:, :, -TAIL:]], axis=2),
            )
        )
        if i + 1 == depth:
            # K_i,V_i exist before attention i. Its output is not needed yet.
            break
        pk, pv = past[i]
        q = attn.q_proj(z).reshape(1, STEP, 12, 128).transpose(0, 2, 1, 3)
        att = mx.fast.scaled_dot_product_attention(
            attn.rope(q, offset=SINK + TAIL),
            attn.rope(mx.concatenate([pk, k], axis=2)),
            mx.concatenate([pv, v], axis=2),
            scale=attn.scale,
            mask="causal",
        )
        x = x + attn.o_proj(att.transpose(0, 2, 1, 3).reshape(1, STEP, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    if async_submit:
        mx.async_eval(pairs)
    else:
        mx.eval(pairs)
    return tuple(pairs)


def seek(model, tape, block, *, async_submit=False):
    """Return (final hidden states, full pre-eviction KV) for a zero-based block.

    async_submit queues intermediate layers without waiting on each predecessor.
    The return value is always fully evaluated, including the final KV.
    """
    if block < 0 or (block + 1) * STEP > tape.size:
        raise IndexError("Seek requires a complete block")
    if block <= LAYERS:
        prefix = tape.read(0, (block + 1) * STEP).reshape(-1, STEP)
        state = State()
        for ids in prefix:
            hidden, full = forward(model, state, ids)
            mx.eval(hidden, full.kv)
            state = carry(full)
        return hidden, full

    # Only the first four vectors of the opening block are permanent. Reuse
    # exactly its original shape to avoid changing the BF16 matmul kernels.
    _, first = forward(model, State(), tape.read(0, STEP))
    sinks = first.gather(np.arange(SINK))
    mx.eval(sinks.kv)
    del first, _
    ids = tape.read((block - LAYERS) * STEP, (block + 1) * STEP).reshape(-1, STEP)
    past = ()
    for depth, row in enumerate(ids[:-1], 1):
        past = _frontier(model, past, sinks, row, depth, async_submit=async_submit)
    hidden, full = forward(model, State(past, SINK + TAIL), ids[-1])
    mx.eval(hidden, full.kv)
    return hidden, full


def window(model, tape, start, stop):
    """Reconstruct a small read window plus sinks from one pre-eviction state."""
    if not SINK <= start < stop <= tape.size or stop - start > TAIL + 1:
        raise ValueError("Window must start after the sinks and fit in TAIL + 1")
    block = (stop - 1) // STEP
    _, state = seek(model, tape, block)
    shift = SINK + TAIL - block * STEP if block else 0
    picked = state.gather(np.r_[0:SINK, start + shift : stop + shift])
    mx.eval(picked.kv)
    return picked
