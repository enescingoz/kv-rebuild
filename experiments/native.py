"""Bounded, single-sequence Qwen2.5 inference on MLX. No text or token replay."""

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

LAYERS = 28
LIMIT = 256
CHUNK = 128
SINK = 4
WIDTH = 20
SLOTS = 5
BYTES_PER_POSITION = LAYERS * 2 * 2 * 128 * 2
CAP = LIMIT * BYTES_PER_POSITION
DEFAULT_MODEL = Path.home() / "models/Qwen2.5-1.5B"


def load_model(path=DEFAULT_MODEL):
    from mlx_lm import load
    from tokenizers import Tokenizer

    path = Path(path).expanduser()
    if not (path / "model.safetensors").is_file():
        raise FileNotFoundError(
            f"Missing base checkpoint at {path}. See README.md for setup."
        )
    net, _ = load(str(path))
    model = net.model
    a = model.args
    shape = (
        a.num_hidden_layers,
        a.num_key_value_heads,
        a.num_attention_heads,
        a.hidden_size,
    )
    if shape != (28, 2, 12, 1536) or model.embed_tokens.weight.dtype != mx.bfloat16:
        raise ValueError("Requires unquantized BF16 Qwen2.5-1.5B")
    return model, Tokenizer.from_file(str(path / "tokenizer.json"))


@dataclass(frozen=True)
class State:
    # Per layer, unrotated K and V in chronological order. RoPE is applied
    # once at read time at compact positions, never repeatedly to BF16 data.
    kv: tuple = ()
    size: int = 0

    @property
    def nbytes(self):
        return sum(t.nbytes for pair in self.kv for t in pair)

    def gather(self, ids):
        if len(ids) > LIMIT:
            raise ValueError("Invalid retained size")
        ix = mx.array(ids, dtype=mx.int32)
        return State(
            tuple((mx.take(k, ix, axis=2), mx.take(v, ix, axis=2)) for k, v in self.kv),
            len(ids),
        )


def forward(model, state, ids):
    """Append new IDs once. The attached cache cannot exceed 256 positions."""
    n = len(ids)
    total = state.size + n
    if n < 1 or total > LIMIT:
        raise ValueError("KV capacity exceeded")
    x = mx.array(ids, dtype=mx.int32)[None]
    h = model.embed_tokens(x)
    pairs = []
    for i, layer in enumerate(model.layers):
        a = layer.self_attn
        z = layer.input_layernorm(h)
        q = a.q_proj(z).reshape(1, n, 12, 128).transpose(0, 2, 1, 3)
        k = a.k_proj(z).reshape(1, n, 2, 128).transpose(0, 2, 1, 3)
        v = a.v_proj(z).reshape(1, n, 2, 128).transpose(0, 2, 1, 3)
        if state.size:
            k0, v0 = state.kv[i]
            k = mx.concatenate((k0, k), axis=2)
            v = mx.concatenate((v0, v), axis=2)
        pairs.append((k, v))
        att = mx.fast.scaled_dot_product_attention(
            a.rope(q, offset=state.size),
            a.rope(k),
            v,
            scale=a.scale,
            mask="causal" if n > 1 else None,
        )
        h = h + a.o_proj(att.transpose(0, 2, 1, 3).reshape(1, n, -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    next_state = State(tuple(pairs), total)
    if next_state.nbytes != total * BYTES_PER_POSITION:
        raise RuntimeError("Unexpected KV shape or dtype")
    return model.norm(h), next_state


WEIGHTS = np.hanning(WIDTH + 2)[1:-1].astype(np.float32)


class Rare:
    """Retain rare spans at prefill time using a bounded, saturating count sketch.

    The sketch holds counts only. Decoding never reads it. Retain up
    to 124 BF16 slots, reserving four positions' worth of space for counts.
    """

    def __init__(self):
        self.counts = np.zeros((3, 16384), dtype=np.uint16)
        self.age = 0
        self.scores = np.full(SLOTS, -np.inf, dtype=np.float32)
        self.tail = np.zeros(0, dtype=np.float32)
        self.used = 0

    @property
    def aux_bytes(self):
        return self.counts.nbytes + self.scores.nbytes + self.tail.nbytes + 16

    def select(self, n, ids):
        return self.choose(n, self.rate(ids))

    def rate(self, ids):
        x = np.asarray(ids, dtype=np.uint32)
        salts = np.array([2654435761, 2246822519, 3266489917], dtype=np.uint32)
        hashed = (salts[:, None] * x[None, :]) >> 18
        # Update including this block so repeated local filler counts as common.
        for row, keys in zip(self.counts, hashed, strict=True):
            unique, freq = np.unique(keys, return_counts=True)
            row[unique] = np.minimum(65535, row[unique] + freq)
        self.age += len(x)
        freq = self.counts[np.arange(3)[:, None], hashed].min(axis=0)
        # Log rarity truncated to stop extremely rare singletons from
        # dominating whole spans. No vocabulary-specific rules.
        return np.minimum(14, np.log2(min(self.age, 65535) / freq.astype(np.float32)))

    def choose(self, n, scores):
        if not self.used:
            # First four initial tokens stay. The rest form the first pool.
            pool = scores[SINK:]
            self.used = 1
            self.tail = pool[-WIDTH:].copy()
            self.scores = pool[: WIDTH * SLOTS].reshape(SLOTS, WIDTH) @ WEIGHTS
            return np.r_[0 : SINK + WIDTH * SLOTS, n - WIDTH : n]
        base = n - len(scores) - len(self.tail)
        if base != SINK + SLOTS * WIDTH:
            raise RuntimeError("Invalid carry layout")
        pool = np.concatenate([self.tail, scores])
        score = np.correlate(pool, WEIGHTS, mode="valid")
        # Keep the final 20 tokens for windows crossing into the next block.
        # A span intersecting this region takes priority over duplicated keys.
        start = int(np.argmax(score))
        spans = np.arange(SINK, base).reshape(SLOTS, WIDTH)
        worst = int(np.argmin(self.scores))
        tail_start = n - WIDTH
        # A maximum against the right edge can be the beginning of a
        # longer high-scoring span. Let the next block supply the ending.
        if start < len(score) - 1 and score[start] > self.scores[worst]:
            self.scores = np.append(np.delete(self.scores, worst), score[start])
            ix = base + start
            spans = np.vstack(
                (np.delete(spans, worst, axis=0), np.arange(ix, ix + WIDTH))
            )
            tail_start = max(tail_start, ix + WIDTH)
        self.tail = pool[tail_start - base :].copy()
        return np.r_[0:SINK, spans.ravel(), tail_start:n]


class Recent:
    """Control keeping the first four tokens and the latest 124 positions."""

    aux_bytes = 0

    def select(self, n, ids):
        keep = LIMIT - CHUNK
        return np.r_[0:SINK, n - keep + SINK : n]


class Stream:
    def __init__(self, model, policy="rare"):
        self.model = model
        if policy not in ("rare", "recent"):
            raise ValueError("Use rare or recent")
        self.selector = Rare() if policy == "rare" else Recent()
        self.state = State()
        self.seen = 0
        self.peak_kv = 0
        self.peak_selector = 0

    def push(self, ids):
        if len(ids) != CHUNK:
            raise ValueError("Pass exactly 128 tokens per step")
        h, full = forward(self.model, self.state, ids)
        good = mx.all(mx.isfinite(h))
        mx.eval(good, full.kv)
        if not good.item():
            raise FloatingPointError(f"Nonfinite model output at {self.seen}")
        selected = self.selector.select(full.size, ids)
        self.peak_kv = max(self.peak_kv, full.nbytes)
        self.peak_selector = max(self.peak_selector, self.selector.aux_bytes)
        if self.peak_kv + self.peak_selector > CAP:
            raise RuntimeError("Exceeded the logical KV and selector budget")
        self.state = full.gather(selected) if len(selected) < full.size else full
        mx.eval(self.state.kv)
        self.seen += len(ids)
        return selected


def generate(model, state, query, count):
    """Greedy decode from KV and query IDs alone, without updating the stream."""
    if count < 1 or len(query) + state.size + count - 1 > LIMIT:
        raise ValueError("Question and answer do not fit")
    out = []
    for _ in range(count):
        h, state = forward(model, state, query)
        logits = model.embed_tokens.as_linear(h[0, -1])
        token = mx.argmax(logits)
        mx.eval(state.kv, token)
        query = [token.item()]
        out.extend(query)
    return out


def save_state(state, path):
    """Only the Qwen K and V tensors. No token IDs, prompts, offsets or selector."""
    data = {
        f"{name}_{i}": t
        for i, pair in enumerate(state.kv)
        for name, t in zip(("k", "v"), pair, strict=True)
    }
    mx.save_safetensors(str(path), data)


def load_state(path):
    data = mx.load(str(path))
    if set(data) != {f"{name}_{i}" for name in ("k", "v") for i in range(LAYERS)}:
        raise ValueError("Expected a Qwen KV snapshot")
    if data["k_0"].ndim != 4:
        raise ValueError("Unexpected KV rank")
    size = data["k_0"].shape[2]
    if not 0 < size <= CHUNK or not all(
        x.shape == (1, 2, size, 128) and x.dtype == mx.bfloat16 for x in data.values()
    ):
        raise ValueError("Unexpected KV dimensions")
    return State(tuple((data[f"k_{i}"], data[f"v_{i}"]) for i in range(LAYERS)), size)
