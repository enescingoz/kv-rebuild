"""Draft with live historical KV. Verify every released prediction by full attention."""

from hashlib import sha256
from time import perf_counter

import mlx.core as mx
import numpy as np

from dense_archive import ForkLayer
from dense_draft import rollback, verified_length
from dense_heads import GROUP, project
from dense_reference import measure
from kv_rebuild import PagedCache
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS
from staged_dense import decoder
from unified_head import UnifiedHead

PAGE = 32
RECENT = 128
SINK = 4


def select(scratch, query, prefix, pages):
    """Rank pages by the strongest query-key affinity across six query heads.

    Sample two keys per page. Use the last row of the *committed* input only.
    Copy the chosen K/V out before the next head overwrites the scratch slab.
    """
    stop = (prefix - RECENT) // PAGE * PAGE
    if not 0 < pages < stop // PAGE - 1:
        raise ValueError("Insufficient historical pages")
    k, v = (a[0, 0, :prefix].view(mx.bfloat16) for a in scratch.arrays)
    q = query[0, :, -1, :]
    scores = q @ k[PAGE : stop : PAGE // 2].T
    rank = mx.max(scores.reshape(GROUP, -1, 2), axis=(0, 2))
    chosen = mx.sort(mx.argpartition(-rank, pages)[:pages]).astype(mx.int32) + 1
    middle = (chosen[:, None] * PAGE + mx.arange(PAGE)).reshape(-1)
    indices = mx.concatenate(
        [mx.arange(SINK), middle, mx.arange(prefix - RECENT, prefix)]
    )
    pair = tuple(mx.take(x, indices, axis=0)[None, None] for x in (k, v))
    mx.eval(pair, chosen)
    mx.synchronize()
    return pair, np.asarray(chosen).copy()


class DynamicReader:
    """One immutable prefix. Each generation starts with a private empty suffix."""

    def __init__(self, archive, output, *, layers=None, model=DEFAULT_MODEL):
        self.archive, self.output = archive, output
        self.layers, self.model = layers, model

    def block(self, i):
        if self.layers is not None and i < len(self.layers):
            return self.layers[i]
        return decoder(self.model, i)

    def verify(self, scratch, cache, inputs, pages):
        # One read of each head across all candidate positions. Separate calls
        # preserve MLX's single-row reduction order and causal suffix lengths.
        states = [
            self.output.embed_tokens(mx.array([ids], dtype=mx.int32)) for ids in inputs
        ]
        sparse, selections = [], []
        for i, c in enumerate(cache):
            block = self.block(i)
            a = block.self_attn
            rows = []
            for h in states:
                q = project(block, h, c)
                rows.append((q, c.tail))
            pieces = [[] for _ in rows]
            heads = []
            for j in range(2):
                scratch.load(self.archive, i, j, c.prefix)
                group = slice(j * GROUP, (j + 1) * GROUP)
                if pages:
                    pair, picked = select(
                        scratch, rows[0][0][:, group], c.prefix, pages
                    )
                    heads.append(pair)
                    selections.append(picked)
                for parts, (q, tail) in zip(pieces, rows, strict=True):
                    parts.append(scratch.attend(q[:, group], a.scale, c.prefix, tail))
            if pages:
                sparse.append(
                    tuple(mx.concatenate(xs, axis=1) for xs in zip(*heads, strict=True))
                )
            for r, parts in enumerate(pieces):
                h = states[r]
                joined = (
                    mx.concatenate(parts, axis=1).transpose(0, 2, 1, 3).reshape(h.shape)
                )
                h = h + a.o_proj(joined)
                states[r] = h + block.mlp(block.post_attention_layernorm(h))
            mx.eval(states)
            del block, a
        return (
            [measure(self.output, self.output.norm(h)) for h in states],
            sparse,
            selections,
        )

    def propose(self, sparse, cache, token, count):
        local = []
        for pair, c in zip(sparse, cache, strict=True):
            kv = tuple(
                mx.concatenate([base, tail], axis=2)
                for base, tail in zip(pair, c.tail, strict=True)
            )
            local.append(PagedCache(kv, c.offset))
        guesses = []
        for _ in range(count):
            h = self.output.embed_tokens(mx.array([[token]], dtype=mx.int32))
            for i, c in enumerate(local):
                h = self.block(i)(h, mask=None, cache=c)
                if self.layers is None or i >= len(self.layers):
                    mx.eval(h)
            token = mx.argmax(
                self.output.embed_tokens.as_linear(self.output.norm(h))
            ).item()
            guesses.append(token)
        return guesses

    def generate(self, ids, steps, draft=3, pages=32, *, on_tokens=None):
        """Generate a fixed number of tokens. Send verified batches to on_tokens.

        The current row is the first guaranteed input of each round. Feed only
        the first mismatch's correction back to the model, never the rejected ID.
        Use draft=0 for an otherwise identical full-scan control.
        """
        if (
            not ids
            or steps < 1
            or len(ids) + steps - 1 > 512
            or draft < 0
            or pages <= 0
        ):
            raise ValueError("Invalid generation parameters")
        start = perf_counter()
        n = self.archive.size
        before = self.archive.bytes_read
        packed_before = getattr(self.archive, "packed_read", 0)
        scratch = UnifiedHead(n + len(ids) + steps - 1)
        cache = [ForkLayer(self.archive, i, n) for i in range(LAYERS)]
        scores, rounds, guesses = [], [], []
        previous = None
        first = None
        while len(scores) < steps:
            inputs = [[scores[-1]["token"]] if scores else ids] + [[t] for t in guesses]
            refresh = draft and len(scores) + 2 < steps
            t = perf_counter()
            full, sparse, chosen = self.verify(
                scratch, cache, inputs, pages if refresh else 0
            )
            keep = verified_length(full, guesses)
            scores.extend(full[:keep])
            if keep < len(full):
                rollback(cache, len(ids) + len(scores) - 1)
            if on_tokens is not None:
                on_tokens(tuple(s["token"] for s in full[:keep]))
            emitted = perf_counter() - start
            if first is None:
                first = emitted
            row = {
                "draft": guesses,
                "released": keep,
                "verified_s": perf_counter() - t,
                "emitted_s": emitted,
            }
            rounds.append(row)
            count = min(draft, steps - len(scores) - 1)
            guesses = []
            if count > 0:
                selection = np.stack(chosen).astype("<i4")
                row["pages_sha256"] = sha256(selection.tobytes()).hexdigest()
                if previous is not None:
                    row["new_pages"] = sum(
                        len(set(a) - set(b))
                        for a, b in zip(selection, previous, strict=True)
                    )
                previous = selection
                t = perf_counter()
                guesses = self.propose(sparse, cache, scores[-1]["token"], count)
                row["draft_s"] = perf_counter() - t
        elapsed = perf_counter() - start
        decoded = self.archive.bytes_read - before
        if decoded != n * BYTES_PER_POSITION * len(rounds):
            raise ValueError("Unexpected prefix read count")
        read = (
            self.archive.packed_read - packed_before
            if hasattr(self.archive, "packed_read")
            else decoded
        )
        return {
            "scores": scores,
            "rounds": rounds,
            "first_s": first,
            "total_s": elapsed,
            "decode_tps": (steps - 1) / (elapsed - first),
            "end_to_end_tps": steps / elapsed,
            "kv_bytes_read": read,
            "decoded_bytes": decoded,
        }
