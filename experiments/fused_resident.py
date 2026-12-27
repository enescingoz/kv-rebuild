"""Opt-in BF16 decoding directly from a validated resident prefix.

Keep the immutable history separate from the question and generated tail.
A proposal can save a model pass. It can never decide which token to emit.
"""

import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import mlx.core as mx

import resident_kv
from cone import Tape
from dense_archive import DenseArchive
from dense_reference import CONTEXT, fingerprint
from dense_session import describe
from fused_metal import pair_attention
from grouped_metal import check_backend, finish_rows, project_rows, qkv_rows
from kv_rebuild import PageIndex
from native import DEFAULT_MODEL, LAYERS


def _copy_match(tail, count, *, adaptive=False):
    low, high = (4, 64) if adaptive else (3, 30)
    for width in range(min(high, len(tail) - 1), low - 1, -1):
        start = len(tail) - width
        suffix = tail[start:]
        for at in range(start - 1, -1, -1):
            if tail[at : at + width] == suffix:
                period = tail[at + width :]
                if adaptive and width < 10:
                    count = min(count, width // 2)
                return (period * ((count + len(period) - 1) // len(period)))[:count]
    return []


def propose(index, tail, count):
    """Use only a matching suffix already in the question, answer or archive."""
    if not count:
        return []
    return _copy_match(tail, count) or index.propose(tail, min(count, 4))


def progression(tail, count, vocabulary):
    """Extend four equally spaced groups. A zero step gives ordinary repeats."""
    for size in range(1, min(len(tail) // 4, 36) + 1):
        groups = [
            tail[-4 * size : -3 * size],
            tail[-3 * size : -2 * size],
            tail[-2 * size : -size],
            tail[-size:],
        ]
        if not all(b - a == c - b == d - c for a, b, c, d in zip(*groups, strict=True)):
            continue
        guesses = []
        for j in range(count):
            turns, slot = divmod(j, size)
            last = int(groups[-1][slot])
            value = last + (1 + turns) * (last - int(groups[-2][slot]))
            if not 0 <= value < vocabulary:
                break
            guesses.append(value)
        return guesses
    return []


def propose_adaptive(index, tail, count, vocabulary):
    """Offer fewer candidates when matches are short or disagree.

    The only inputs are the immutable prefix and tokens the user or exact
    decoder has already supplied. A guess may be wrong at any position.
    """
    if not count or not tail:
        return []
    offered = progression(tail, count, vocabulary) or _copy_match(
        tail, count, adaptive=True
    )
    if offered:
        return offered

    # Find the longest archived suffix with at least one following token.
    hits = index.hits.get(tail[-1])
    if hits is None:
        return []
    ids = index.ids
    hits = hits[hits + 1 < len(ids)]
    following = None
    matched = 0
    for width in range(2, min(len(tail), 32) + 1):
        hits = hits[hits >= width - 1]
        hits = hits[ids[hits + 1 - width] == tail[-width]]
        if not len(hits):
            break
        following = hits + 1
        matched = width
    if matched < 3:
        return []
    limit = 1 if matched == 3 else 2 if matched == 4 else 4 if matched < 9 else count
    result = []
    for _ in range(min(count, limit)):
        choices = ids[following]
        # A tie favors the most recent continuation.
        value, support = Counter(choices[::-1].tolist()).most_common(1)[0]
        if 2 * support < len(following):
            break
        result.append(value)
        following = following[(choices == value) & (following + 1 < len(ids))] + 1
        if not len(following):
            break
    return result


def verified_count(proposals, targets, stops=()):
    """Include the first correction or bonus token. Ignore the rejected suffix."""
    if len(targets) != len(proposals) + 1:
        raise ValueError("Missing verification row")
    for i, target in enumerate(targets):
        if target in stops or i == len(proposals) or target != proposals[i]:
            return i + 1


def _single(x, block, position):
    a = block.self_attn
    z = block.input_layernorm(x)

    def apply(t):
        return a.rope(t(z).reshape(1, -1, 1, 128), offset=position)[:, :, 0, :]

    return apply(a.q_proj), apply(a.k_proj), a.v_proj(z).reshape(1, 2, 128)


def chain(model, history, tails, tokens, n):
    """Evaluate a causal chain using the stock one-row reduction for each row."""
    w = len(tokens)
    x = model.embed_tokens(mx.array(tokens, mx.int32))
    position = n + tails[0][0].shape[2]
    offsets = mx.arange(position, position + w, dtype=mx.int32)
    following = []
    for b, c, z in zip(model.layers, tails, history, strict=True):
        q, k, v = _single(x, b, position) if w == 1 else qkv_rows(x, b, offsets)
        tail = tuple(
            mx.concatenate([a, y.transpose(1, 0, 2)[None]], axis=2)
            for a, y in zip(c, (k, v), strict=True)
        )
        y = pair_attention(q, z, tail)
        following.append(tail)
        if w == 1:
            h = x + b.self_attn.o_proj(y.reshape(x.shape))
            x = h + b.mlp(b.post_attention_layernorm(h))
        else:
            x = finish_rows(x, y, b)
    h = model.norm(x)
    logits = (
        model.embed_tokens.as_linear(h)
        if w == 1
        else project_rows(h, model.embed_tokens)
    )
    return following, logits


class _RawPrefix:
    def __init__(self, n, pair):
        self.offset = n
        self.pair = pair
        self.tail = None

    def update_and_fetch(self, k, v):
        self.tail = (k, v)
        self.offset += k.shape[2]
        return tuple(
            mx.concatenate([a, b], axis=2)
            for a, b in zip(self.pair, self.tail, strict=True)
        )


class FusedReader:
    """Open a local full-attention session. This path never changes its files."""

    def __init__(self, directory, packed_layers=LAYERS):
        check_backend()
        if not 0 <= packed_layers <= LAYERS:
            raise ValueError("Invalid number of packed layers")
        root = Path(directory)
        tape = Tape((root / "input.qbc").read_bytes())
        archive = DenseArchive(root, describe(DEFAULT_MODEL, tape))
        n = archive.size
        if n < 4096:
            raise ValueError("The audited two-pass kernels need a longer prefix")
        self.archive = archive
        self.packed_layers = packed_layers
        meta = json.loads((root / "manifest.json").read_bytes())
        items = mx.load(str(root / resident_kv.FILE)) if packed_layers else {}
        self.history = []
        self.kv_bytes = 0
        for i in range(LAYERS):
            if i < packed_layers:
                pair = []
                for key, digest in zip("kv", meta["layer_sha256"][i], strict=True):
                    data = [items[f"{i}{key}{j}"] for j in range(5)]
                    resident_kv.validate(data, n, digest)
                    self.kv_bytes += sum(x.nbytes for x in data)
                    pair.append(data)
            else:
                pair = archive.load(i, n)
                mx.eval(pair)
                self.kv_bytes += sum(x.nbytes for x in pair)
            self.history.append(pair)
        del items
        mx.clear_cache()
        self.model, self.tok = resident_kv.load_qwen(DEFAULT_MODEL)
        self.index = PageIndex(tape.read(0, n), self.tok)
        mx.clear_cache()

    def prompt(self, query):
        """Use stock causal prefill on the new prompt only."""
        n = self.archive.size
        if not query or n + len(query) > CONTEXT:
            raise ValueError("Empty or oversized question")
        h = self.model.embed_tokens(mx.array(query, dtype=mx.int32)[None])
        tails = []
        mask = "causal" if len(query) > 1 else None
        for i, (block, pair) in enumerate(
            zip(self.model.layers, self.history, strict=True)
        ):
            cache = (resident_kv.Prefix if i < self.packed_layers else _RawPrefix)(
                n, pair
            )
            h = block(h, mask=mask, cache=cache)
            mx.eval(h, cache.tail)
            tails.append(cache.tail)
        logits = self.model.embed_tokens.as_linear(self.model.norm(h[:, -1:])).reshape(
            -1
        )
        return tails, logits

    def generate(
        self,
        query,
        steps,
        depth=5,
        *,
        stop_ids=(),
        on_tokens=None,
        audit=False,
        adaptive=False,
    ):
        """Generate one greedy stream. Only the verified prefix reaches the callback."""
        n = self.archive.size
        query = list(map(int, query)) if adaptive else list(query)
        total = len(query) + steps - 1
        if (
            not query
            or not 1 <= steps
            or total > 512
            or n + total > CONTEXT
            or not 0 <= depth <= 15
        ):
            raise ValueError("Invalid prompt, continuation or proposal length")
        started = perf_counter()
        tails, first = self.prompt(query)
        ids = [mx.argmax(first).item()]
        hashes = [fingerprint(first)] if audit else []
        if on_tokens:
            on_tokens(ids.copy())
        first_s = perf_counter() - started
        rounds = []
        while len(ids) < steps and ids[-1] not in stop_ids:
            count = min(depth, steps - len(ids) - 1)
            proposals = (
                propose_adaptive(
                    self.index,
                    query + ids,
                    count,
                    self.model.embed_tokens.weight.shape[0],
                )
                if adaptive
                else propose(self.index, query + ids, count)
            )
            following, rows = chain(
                self.model, self.history, tails, [ids[-1], *proposals], n
            )
            targets = mx.argmax(rows, axis=1).tolist()
            keep = verified_count(proposals, targets, stop_ids)
            ids.extend(targets[:keep])
            if audit:
                hashes.extend(fingerprint(rows[i]) for i in range(keep))
            end = len(query) + len(ids) - 1
            tails = [tuple(y[:, :, :end] for y in pair) for pair in following]
            if on_tokens:
                on_tokens(targets[:keep])
            rounds.append((len(proposals), keep, perf_counter() - started))
        elapsed = perf_counter() - started
        return {
            "ids": ids,
            "logits": hashes,
            "depth": depth,
            **({"adaptive": True} if adaptive else {}),
            "rounds": rounds,
            "first_s": first_s,
            "seconds": elapsed,
            "decode_tps": (len(ids) - 1) / (elapsed - first_s)
            if len(ids) > 1
            else None,
        }
