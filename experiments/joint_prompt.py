"""Verify a prompt and its first candidate continuations in one full KV pass.

A sample built from the final 24 historical IDs lets us propose before the
new prompt has been processed. The exact prompt uses stock causal attention.
Each candidate uses a private path and the same 64 FP32 stripes as one-token
verification. The draft model never supplies hidden states to the verifier.
"""

import gc
from hashlib import sha256
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from branch_verify import choose
from dense_heads import project
from fused_metal import weighted_draft
from grouped_verify import make_tails
from live_kv import LiveRows
from native import DEFAULT_MODEL, LAYERS
from prefetch_head import PrefetchHead
from priority_verify import forecast, propose_tree
from segment_metal import feed_tiles
from segment_verify import SegmentReader, _finish, _LazyBlocks, _project
from staged_dense import decoder, head


def _clear():
    mx.synchronize()
    gc.collect()
    mx.clear_cache()


def _prompt_block(block, h, attention):
    z = h + block.self_attn.o_proj(attention.reshape(h.shape))
    return z + block.mlp(block.post_attention_layernorm(z))


def proposals(reader, ids, steps, width, fan, temperature, stops):
    """Use a synthetic root in the heap, then replace it with the entire prompt."""
    if steps == 1:
        return [(-1, ids)]
    n = reader.archive.size
    model = head(DEFAULT_MODEL)
    model.layers = list(_LazyBlocks())
    x = model.embed_tokens(mx.array(ids, mx.int32)[None])
    # Until the first prompt finishes, the table can propose IDs only.
    # The prompt verifier checks all rows and uses the original KV directly.
    draft_first = reader.table.proposal if reader.reopen else reader.table.attend
    tail = []
    for layer, block in enumerate(model.layers):
        c = SimpleNamespace(tail=None, offset=n)
        q = project(block, x, c)[0].transpose(1, 0, 2)
        tail.append(c.tail)
        pieces = []
        if layer:
            k, v, bias = reader.bank[layer]
            for start in range(0, len(ids), 16):
                end = min(len(ids), start + 16)
                suffix = [a[:, :, :end] for a in c.tail]
                pieces.append(weighted_draft(q[start:end], (k, v), suffix, bias))
        else:
            for j in range(len(ids)):
                suffix = tuple(a[:, :, : j + 1] for a in c.tail)
                pieces.append(draft_first(q[j : j + 1], suffix))
        x = _prompt_block(block, x, mx.concatenate(pieces, axis=0))
        mx.eval(x, c.tail)
    logits = (
        model.embed_tokens.as_linear(model.norm(x[:, -1:]))
        .reshape(-1)
        .astype(mx.float32)
    )
    choices = mx.argsort(-logits)[:fan].astype(mx.int32)
    values = mx.take(logits, choices) / temperature
    logp = values - mx.logsumexp(values)
    initial = choices.tolist(), logp.tolist(), tail

    def predict(cache, token):
        if token == -1:
            return initial
        return forecast(
            model, reader.bank, draft_first, cache, n, token, fan, temperature
        )

    nodes = propose_tree(-1, None, predict, steps, width + 1, stop_ids=stops)
    return [(-1, ids), *nodes[1:]]


def prompt_paths(nodes, stops):
    """Row zero is the full prompt. It is never padded into a generated path."""
    if not nodes or nodes[0][0] != -1 or not nodes[0][1] or len(nodes) > 33:
        raise ValueError("Invalid prompt tree")
    live = [[]]
    edges = set()
    for j, (parent, tokens) in enumerate(nodes[1:]):
        if (
            not 0 <= parent <= j
            or len(tokens) != 1
            or tokens[0] in stops
            or (parent, tokens[0]) in edges
        ):
            raise ValueError("Duplicate, future or terminal branch")
        edges.add((parent, tokens[0]))
        live.append(live[parent] + [j])
    return live[1:]


def verify_prompt(reader, nodes, stops):
    """Read all 28 layers once. Keep suffixes only on the selected path."""
    live = prompt_paths(nodes, stops)
    n = reader.archive.size
    ids = nodes[0][1]
    sizes = [len(ids) + len(a) for a in live]
    model = head(DEFAULT_MODEL)
    h = model.embed_tokens(mx.array(ids, mx.int32)[None])
    if live:
        x = model.embed_tokens(mx.array([r[0] for _, r in nodes[1:]], mx.int32))
        end = max(sizes) - len(ids)
        path = mx.array([a + [0] * (end - len(a)) for a in live], mx.int32)
        lengths = mx.array(sizes, mx.int32)
        offsets = lengths + n - 1
    tails = []
    cache = []
    reader.tracker.begin()
    with PrefetchHead(n + len(ids), overlap=reader.overlap) as stream:
        for layer in range(LAYERS):
            block = decoder(DEFAULT_MODEL, layer)
            c = SimpleNamespace(tail=None, offset=n)
            q = project(block, h, c)
            cache.append(c)
            if live:
                cq, ck, cv = _project(x, block, offsets)
                pair = make_tails(c.tail, (ck, cv), path)
                tails.append(pair)
            exact = []
            branches = []
            for idx in range(2):
                stream.load(reader.archive, layer, idx, n)
                group = slice(idx * 6, idx * 6 + 6)
                exact.append(
                    stream.attend(q[:, group], block.self_attn.scale, n, c.tail)
                )
                k, v = (z[0, 0, :n].view(mx.bfloat16) for z in stream.live.arrays)
                if reader.reopen and layer == 0:
                    reader.table.check(idx, (k, v))
                # Only the true prompt's final query may refresh the sample.
                for start in range(0, n, 131072):
                    chunk = slice(start, start + 131072)
                    reader.tracker.collect(
                        layer, idx, start, k[chunk], v[chunk], q[:, group, -1]
                    )
                if live:
                    y = feed_tiles(
                        cq[:, group],
                        k,
                        v,
                        pair[0][:, idx],
                        pair[1][:, idx],
                        lengths,
                        None,
                        True,
                        single_exp=True,
                        tile_rows=reader.tile_rows,
                    )
                    mx.eval(y)
                    branches.append(y)
                # The CPU can overwrite this buffer on the next load.
                mx.synchronize()
            reader.tracker.apply(layer, reader.bank)
            h = _prompt_block(
                block, h, mx.concatenate(exact, axis=1).transpose(0, 2, 1, 3)
            )
            if live:
                x = _finish(x, mx.concatenate(branches, axis=1), block)
                mx.eval(x, pair)
            mx.eval(h)
            del block
    reader.tracker.finish()
    states = [h]
    if live:
        states.extend(x[j][None, None] for j in range(len(live)))
    scores, selected = choose(model, states, nodes)
    if selected:
        keep = sizes[selected - 1]
        cache = [
            SimpleNamespace(
                offset=n + keep,
                tail=tuple(
                    mx.contiguous(a[selected - 1 : selected, :, :keep]) for a in pair
                ),
            )
            for pair in tails
        ]
        mx.eval([c.tail for c in cache])
    return scores, cache, selected


def pilot_ids(ids, spread):
    """Select 24 historical IDs before seeing any request."""
    if len(ids) < 24:
        raise ValueError("Need at least 24 historical positions")
    if spread:
        offsets = np.linspace(0, len(ids) - 1, 24, dtype=np.int32)
        return [int(ids[j]) for j in offsets]
    return list(map(int, ids[-24:]))


class JointReader(SegmentReader):
    """Sequential independent questions sharing one verified pilot sample."""

    def __init__(
        self,
        archive,
        pool,
        ids,
        ahead=3,
        *,
        rank_rows=65536,
        band=16384,
        tile_rows=65536,
        overlap=False,
        pilot_file=None,
        spread=False,
    ):
        super().__init__(
            archive,
            pool,
            ids,
            ahead,
            large=True,
            rank_rows=rank_rows,
            band=band,
            table_verify=True,
            tile_rows=tile_rows,
        )
        if not band:
            raise ValueError("Joint prompts need a live sample")
        self.overlap = overlap
        begin = perf_counter()
        start = getattr(archive, "packed_read", archive.bytes_read)
        pilot = pilot_ids(ids, spread)
        self.reopen = False
        extra = {"selection": "spread", "queries_per_head": 24} if spread else {}
        if pilot_file is not None:
            import proposal_bank

            key = proposal_bank.labels(archive, ids, rank_rows)
            if spread:
                key["pilot"] = "spread-24"
            self.reopen = pilot_file.exists()
        if self.reopen:
            self.bank, self.base, self.signature, checksum = proposal_bank.load(
                pilot_file, key, archive.size, rank_rows
            )
        else:
            first, cache, self.bank, self.signature = self._prepare(
                pilot, window=24 if spread else 8
            )
            del first, cache
            self.base = self.tracker.base
            self.tracker = None
            if pilot_file is not None:
                checksum = proposal_bank.save(pilot_file, key, self.bank, self.base)
        if pilot_file is not None:
            extra = {
                **extra,
                "bank_mode": "read" if self.reopen else "write",
                "bank_bytes": pilot_file.stat().st_size,
                "bank_sha256": checksum,
            }
        self.checking = False
        self.busy = False
        _clear()
        used = getattr(archive, "packed_read", archive.bytes_read) - start
        if used != (0 if self.reopen else self._expected_reads(0)[1]):
            raise RuntimeError("Incomplete historical pilot")
        self.pilot = {
            **extra,
            "tokens": len(pilot),
            "prompt_sha256": sha256(np.asarray(pilot, "<u4").tobytes()).hexdigest(),
            "sample_sha256": self.signature,
            "kv_bytes_read": used,
            "seconds": perf_counter() - begin,
        }

    def _start(self, ids, steps, width, fan, temperature, stops):
        t0 = perf_counter()
        before = getattr(self.archive, "packed_read", self.archive.bytes_read)
        self.tracker = LiveRows(self.archive.size, self.band)
        self.tracker.base = self.base
        if self.checking:
            raise RuntimeError("Incomplete first request. Reopen the archive")
        self.checking = self.reopen
        nodes = proposals(self, ids, steps, width, fan, temperature, stops)
        _clear()
        t1 = perf_counter()
        scores, cache, selected = verify_prompt(self, nodes, stops)
        if self.table.checked != {0, 1}:
            raise RuntimeError("Unchecked first layer")
        if self.reopen and hasattr(self.archive, "finish_prompt"):
            self.archive.finish_prompt()
        read = getattr(self.archive, "packed_read", self.archive.bytes_read) - before
        if read != self._expected_reads(0)[1]:
            raise RuntimeError("Incomplete joint prompt scan")
        self.initial = {
            "nodes": [[p, r[0]] for p, r in nodes[1:]],
            "chosen": selected,
            "released": len(scores),
            "draft_s": t1 - t0,
            "verify_s": perf_counter() - t1,
            "refresh": self.tracker.history.pop(),
        }
        self.reopen = self.checking = False
        self.wait_s = 0.0
        self.reused = []
        return scores, cache, self.bank, self.signature

    def _restore(self):
        """Drop live rows and undo overlap masking before the next question."""
        for layer in range(1, LAYERS):
            limit = len(self.base[layer, 0][0])
            if self.bank[layer][2].shape[2] == limit:
                continue
            pair = tuple(mx.contiguous(a[:, :, :limit]) for a in self.bank[layer][:2])
            bias = mx.array(np.stack([self.base[layer, h][1] for h in (0, 1)]))[None]
            self.bank[layer] = (*pair, bias)
            mx.eval(self.bank[layer])
        _clear()

    def generate(self, *args, **kwargs):
        if self.busy:
            raise RuntimeError("Finish the current request before asking another")
        self.busy = True
        try:
            result = super().generate(*args, **kwargs)
        finally:
            start = perf_counter()
            self._restore()
            self.busy = False
        result.update(
            method="joint_prompt", initial=self.initial, reset_s=perf_counter() - start
        )
        if self.overlap:
            result["joint_dispatch"] = "overlap"
        if result["rounds"] and result["rounds"][0].get(
            "forecasts", len(result["rounds"][0]["nodes"]) - 1
        ):
            result["fresh_rows_used"] += self.initial["refresh"]["outside_base"]
        return result
