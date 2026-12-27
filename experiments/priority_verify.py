"""Use both prefetch buffers for the draft's first layer, then verify the tree.

Only predictions selected by the full attention model are emitted. Later
draft layers use a prompt-conditioned sample of the original KV rows.
"""

import heapq
from math import isfinite
from time import perf_counter

import mlx.core as mx

from fused_metal import weighted_draft
from fused_resident import _single
from grouped_metal import attention_rows, check_backend
from grouped_verify import GroupedReader
from native import BYTES_PER_POSITION, LAYERS
from prefetch_head import PrefetchHead
from priority_cache import prepare


class PrimedHeads(PrefetchHead):
    """Expose both heads of layer zero before the first buffer switch.

    The full verification scan takes ownership when it requests (0,0).
    It consumes the same two heads in order, without a redundant disk read.
    """

    def __init__(self, capacity):
        super().__init__(capacity)
        self.primed = False

    def prime(self, store, n):
        if self.primed or self.pending is not None:
            raise RuntimeError("Finish the previous scan first")
        super().load(store, 0, 0, n)
        self.pending[-1].result()
        self.primed = True
        return [
            tuple(z[0, 0, :n].view(mx.bfloat16) for z in s.arrays)
            for s in (self.live, self.spare)
        ]

    def load(self, store, layer, head, prefix):
        if self.primed:
            if (
                (layer, head) != (0, 0)
                or self.pending[0] is not store
                or self.pending[2] != prefix
            ):
                raise ValueError("Inconsistent first head")
            self.primed = False
            return
        super().load(store, layer, head, prefix)


def forecast(model, bank, first_heads, tail, n, token, fan, temperature):
    """Return approximate next-token choices and a private, uncommitted tail."""
    x = model.embed_tokens(mx.array([token], mx.int32))
    pos = n + tail[0][0].shape[2]
    extra = []
    for i, b in enumerate(model.layers):
        q, k, v = _single(x, b, pos)
        pair = tuple(
            mx.concatenate([a, y[:, :, None, :]], axis=2)
            for a, y in zip(tail[i], (k, v), strict=True)
        )
        extra.append(pair)
        if i:
            y = weighted_draft(q, bank[i][:2], pair, bank[i][2])
        elif callable(first_heads):
            y = first_heads(q, pair)
        else:
            pieces = []
            for head in (0, 1):
                private = [a[:, head] for a in pair]
                pieces.append(
                    attention_rows(
                        q[:, head * 6 : head * 6 + 6],
                        *first_heads[head],
                        *private,
                        [pos - n + 1],
                    )
                )
            y = mx.concatenate(pieces, axis=1)
        z = x + b.self_attn.o_proj(y.reshape(x.shape))
        x = z + b.mlp(b.post_attention_layernorm(z))
    logits = model.embed_tokens.as_linear(model.norm(x))[0].astype(mx.float32)
    ix = mx.argsort(-logits)[:fan].astype(mx.int32)
    scores = mx.take(logits, ix) / temperature
    logp = scores - mx.logsumexp(scores)
    mx.eval(logp, ix, extra)
    return ix.tolist(), logp.tolist(), extra


def propose_tree(token, tail, predict, limit, width, *, stop_ids=()):
    """Spend a fixed node budget on likely paths. Parent indices precede children."""
    heap = [(0.0, -1, 0, token)]
    nodes = []
    private = []
    while heap and len(nodes) < width:
        cost, parent, depth, token = heapq.heappop(heap)
        # The parent already predicts this token. Once a stop is the most
        # likely remaining continuation, verify the partial tree now.
        # A false stop just triggers a correction and another round.
        if nodes and token in stop_ids:
            break
        i = len(nodes)
        nodes.append((parent, [token]))
        if len(nodes) == width or depth == limit - 1:
            private.append(None)
            continue
        guesses, logp, state = predict(private[parent] if parent != -1 else tail, token)
        private.append(state)
        for choice, prob in zip(guesses, logp, strict=True):
            heapq.heappush(heap, (cost - prob, i, depth + 1, choice))
    return nodes


class PriorityReader(GroupedReader):
    """Read full KV once per verification round for one greedy continuation."""

    max_width = 16

    def __init__(self, archive, model):
        super().__init__(archive, model, layers=model.layers)

    def _prepare(self, ids):
        return prepare(self.archive, self.output, ids)

    def _workspace(self, capacity, bank):
        return PrimedHeads(capacity)

    def _verify(self, work, cache, nodes):
        scores, new, _, _, selected = self.scan(work, cache, nodes, 0)
        return scores, new, selected

    def _expected_reads(self, rounds):
        """One complete read for the prompt and each verification pass."""
        raw = self.archive.size * BYTES_PER_POSITION
        return raw * (1 + rounds), getattr(self.archive, "packed_bytes", raw) * (
            1 + rounds
        )

    def _start(self, ids, steps, width, fan, temperature, stops):
        """Return scores already verified by the prompt scan and their suffix."""
        first, cache, bank, sig = self._prepare(ids)
        return [first], cache, bank, sig

    def generate(
        self,
        ids,
        steps,
        width=12,
        fan=3,
        temperature=0.6,
        *,
        on_tokens=None,
        stop_ids=(),
    ):
        check_backend()
        n = self.archive.size
        ids = list(ids)
        if not (
            4096 <= n <= 2**21
            and ids
            and steps >= 1
            and len(ids) + steps - 1 <= 512
            and 1 <= width <= self.max_width
            and 1 <= fan <= 16
            and isfinite(temperature)
            and 0 < temperature <= 10
        ):
            raise ValueError("Invalid history, suffix or search configuration")
        start = perf_counter()
        before = self.archive.bytes_read
        prior = getattr(self.archive, "packed_read", 0)
        stops = set(stop_ids)
        scores, cache, bank, sig = self._start(
            ids, steps, width, fan, temperature, stops
        )
        initial = len(scores)
        if (
            not 1 <= initial <= steps
            or any(row["token"] in stops for row in scores[:-1])
            or len(cache) != LAYERS
            or any(c.offset != n + len(ids) + initial - 1 for c in cache)
        ):
            raise RuntimeError("Prompt scan committed an invalid suffix")
        if on_tokens:
            on_tokens(tuple(row["token"] for row in scores))
        first_s = perf_counter() - start
        rounds = []
        if initial < steps and scores[-1]["token"] not in stops:
            with self._workspace(n + len(ids) + steps - 1, bank) as work:
                while len(scores) < steps:
                    t0 = perf_counter()
                    heads = work.prime(self.archive, n)
                    t1 = perf_counter()

                    forecasts = 0

                    def predict(tail, token, heads=heads):
                        nonlocal forecasts
                        forecasts += 1
                        return forecast(
                            self.output, bank, heads, tail, n, token, fan, temperature
                        )

                    remaining = steps - len(scores)
                    nodes = propose_tree(
                        scores[-1]["token"],
                        [c.tail for c in cache],
                        predict,
                        remaining,
                        width,
                        stop_ids=stops,
                    )
                    mx.synchronize()
                    del predict, heads
                    t2 = perf_counter()
                    out, cache, selected = self._verify(work, cache, nodes)
                    if (
                        len(out) > remaining
                        or len(cache) != LAYERS
                        or any(
                            c.offset != n + len(ids) + len(scores) + len(out) - 1
                            for c in cache
                        )
                    ):
                        raise RuntimeError("Verification committed an invalid suffix")
                    take = next(
                        (i + 1 for i, s in enumerate(out) if s["token"] in stops),
                        len(out),
                    )
                    scores.extend(out[:take])
                    if on_tokens:
                        on_tokens(tuple(s["token"] for s in out[:take]))
                    emitted = perf_counter()
                    rounds.append(
                        {
                            "nodes": [[parent, t[0]] for parent, t in nodes],
                            "chosen": selected,
                            "released": take,
                            **({"forecasts": forecasts} if stops else {}),
                            "prime_s": t1 - t0,
                            "draft_s": t2 - t1,
                            "verify_s": emitted - t2,
                            "emitted_s": emitted - start,
                        }
                    )
                    if scores[-1]["token"] in stops:
                        break
        total = perf_counter() - start
        decoded = self.archive.bytes_read - before
        read = (
            self.archive.packed_read - prior
            if hasattr(self.archive, "packed_read")
            else decoded
        )
        if (decoded, read) != self._expected_reads(len(rounds)):
            raise RuntimeError("Unexpected prefix reads")
        return {
            "method": "priority_tree",
            "tokens": n,
            "width": width,
            "fan": fan,
            "temperature": temperature,
            "sample_sha256": sig,
            "first_s": first_s,
            "total_s": total,
            "decode_tps": (len(scores) - initial) / (total - first_s)
            if len(scores) > initial
            else None,
            "end_to_end_tps": len(scores) / total,
            "kv_bytes_read": read,
            "decoded_bytes": decoded,
            "rounds": rounds,
            "scores": scores,
        }
