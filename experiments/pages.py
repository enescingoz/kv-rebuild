"""Budgeted KV pages for fragmented identifiers in the Qwen2.5 byte-BPE stream.

Ingest never sees prompts. The sealed reader sees no source IDs, offsets,
selector scores or labels. Its lexical routing signal is layer zero's V.
"""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from native import BYTES_PER_POSITION, SINK, State, forward, generate

STEP = 64
TAIL = 24
WIDTH = 20
PAGES = 22
BITS = 5
GROUP = 64
CAP = 7_000_000
LEFT = WIDTH // 2
# Account for all 24 tail flags, a 64-bit offset & score per page, and
# two 64-bit counters. The runtime's container overhead is measured separately.
META = TAIL + PAGES * 16 + 16


def flags(tok, ids):
    """Two bits per piece. Continue an ASCII word, or look like a word."""
    tags = bytearray()
    for token in ids:
        s = tok.id_to_token(int(token))
        word = s.lstrip("Ġ")
        tags.append(
            int(s.isascii() and s.isalnum())
            + 2 * int(len(word) >= 2 and word.isascii() and word.isalpha())
        )
    return bytes(tags)


def candidates(tags, offset, before, final):
    """Emit a window once its right half is available, including across steps."""
    for i, tag in enumerate(tags):
        pos = offset + i
        if not tag & 1 or (i and tags[i - 1] & 1):
            continue
        start = max(SINK, pos - LEFT)
        end = start + WIDTH
        if end <= before or (end > offset + len(tags) and not final):
            continue
        if end > offset + len(tags):
            start = offset + len(tags) - WIDTH
        run = 1
        while run < WIDTH - LEFT and i + run < len(tags) and tags[i + run] & 1:
            run += 1
        if run < 2:
            continue
        words = sum(bool(t & 2) for t in tags[max(0, i - LEFT) : i])
        # A fragmented literal near prose outranks punctuation and numeric lists.
        yield start, run * (2 + words)


def choose(existing, offers):
    """Greedy nonoverlapping windows. Use the more recent one on ties."""
    picked = {}
    for pos, score in sorted(
        [*existing.items(), *offers], key=lambda item: (item[1], item[0]), reverse=True
    ):
        if all(abs(pos - other) >= WIDTH for other in picked):
            picked[pos] = score
        if len(picked) == PAGES:
            break
    return picked


@dataclass(frozen=True)
class Page:
    arrays: tuple

    @classmethod
    def pack(cls, state, start):
        x = mx.stack(
            [v[:, :, start : start + WIDTH] for pair in state.kv for v in pair]
        )
        arrays = mx.quantize(x, group_size=GROUP, bits=BITS)
        mx.eval(arrays)
        return cls(arrays)

    @property
    def nbytes(self):
        return sum(x.nbytes for x in self.arrays)

    def unpack(self):
        return mx.dequantize(*self.arrays, group_size=GROUP, bits=BITS)

    def values(self):
        # Dequantize just V at the first layer. Its input is context independent.
        return (
            mx.dequantize(*(x[1, 0] for x in self.arrays), group_size=GROUP, bits=BITS)
            .transpose(1, 0, 2)
            .reshape(WIDTH, -1)
        )


def matrix(model, pages, ids):
    """Lexical overlap from approximate first-layer values, without a text index."""
    layer = model.layers[0]
    z = layer.input_layernorm(model.embed_tokens(mx.array(ids, dtype=mx.int32)))
    query = layer.self_attn.v_proj(z)
    # Apply identical rounding to the query and the cache.
    query = mx.dequantize(
        *mx.quantize(query, group_size=GROUP, bits=BITS), group_size=GROUP, bits=BITS
    )
    memory = mx.concatenate([page.values() for page in pages])

    def unit(x):
        x = x.astype(mx.float32)
        return x / mx.maximum(mx.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

    return np.asarray(unit(memory) @ unit(query).T).reshape(len(pages), WIDTH, -1)


def rank(sim):
    hits = sim.max(axis=1) > 0.97
    df = hits.sum(axis=0)
    # Repeated boilerplate has near zero weight. A tie favors the newest page.
    scores = hits @ np.log((1 + len(hits)) / (1 + df)) ** 2
    return np.argsort(scores, kind="stable")[::-1].tolist()


@dataclass(frozen=True)
class Reader:
    sinks: State
    pages: tuple

    @property
    def nbytes(self):
        return self.sinks.nbytes + sum(page.nbytes for page in self.pages)

    def route(self, model, tok, ids):
        if not self.pages:
            return []
        terms = [i for i in ids if any(c.isalnum() for c in tok.decode([i]))]
        return rank(matrix(model, self.pages, terms or ids))

    def materialize(self, picks):
        """Turn selected pages back into BF16, preserving chronological order."""
        if not picks:
            return self.sinks
        x = mx.concatenate([self.pages[i].unpack() for i in sorted(picks)], axis=3)
        pairs = tuple(
            tuple(mx.concatenate([v, x[2 * i + j]], axis=2) for j, v in enumerate(pair))
            for i, pair in enumerate(self.sinks.kv)
        )
        return State(pairs, self.sinks.size + WIDTH * len(picks))

    def answer(self, model, tok, ids, count=6, *, newest=False):
        if not len(ids) or count < 1:
            raise ValueError("Expected a prompt and positive output length")
        n = SINK + (WIDTH if self.pages else 0) + len(ids) + count - 1
        if self.nbytes + n * BYTES_PER_POSITION > CAP:
            raise ValueError("Read exceeds 7 MB logical budget")
        order = (
            [len(self.pages) - 1]
            if newest and self.pages
            else self.route(model, tok, ids)
        )
        picks = order[:1]
        reply = generate(model, self.materialize(picks), ids, count)
        return reply, picks


class PagedStream:
    def __init__(self, model, tok):
        self.model, self.tok = model, tok
        self.state = State()
        self.tags = b""
        self.seen = 0
        self.scores = {}
        self.bank = {}
        self.peak = 0

    def push(self, ids, *, final=False):
        if len(ids) != STEP:
            raise ValueError(f"Expected {STEP} IDs")
        h, full = forward(self.model, self.state, ids)
        good = mx.all(mx.isfinite(h))
        mx.eval(good, full.kv)
        if not good.item():
            raise FloatingPointError(f"Nonfinite output at {self.seen}")
        offset = self.seen - len(self.tags)
        tags = self.tags + flags(self.tok, ids)
        offers = candidates(tags, offset, self.seen, final)
        self.scores = choose(self.scores, offers)
        shift = SINK if self.seen else 0
        self.bank = {i: p for i, p in self.bank.items() if i in self.scores}
        for start in self.scores:
            if start not in self.bank:
                at = start - offset + shift
                if not 0 <= at <= full.size - WIDTH:
                    raise RuntimeError("Window outside live KV")
                self.bank[start] = Page.pack(full, at)
        self.peak = max(
            self.peak, full.nbytes + META + sum(p.nbytes for p in self.bank.values())
        )
        if self.peak > CAP:
            raise RuntimeError("Write exceeds 7 MB logical budget")
        self.tags = tags[-TAIL:]
        self.state = full.gather(np.r_[0:SINK, full.size - TAIL : full.size])
        mx.eval(self.state.kv)
        self.seen += STEP

    def seal(self):
        if not self.seen:
            raise ValueError("Empty stream")
        sinks = self.state.gather(np.arange(SINK))
        mx.eval(sinks.kv)
        return Reader(sinks, tuple(self.bank[i] for i in sorted(self.bank)))
