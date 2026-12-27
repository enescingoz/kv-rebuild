"""Share one disk scan among rival causal continuations of an immutable prefix."""

from hashlib import sha256
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from dense_heads import GROUP, project
from dense_reference import measure
from dynamic_kv import DynamicReader
from kv_rebuild import PagedCache
from native import BYTES_PER_POSITION, LAYERS
from prefetch_head import PrefetchHead


def take_top(scores, count):
    return mx.argpartition(-scores, count - 1)[:count].astype(mx.int32)


def history(slab, query, n, budget):
    """Choose rows for the *draft only*, scoring all historical keys in place."""
    k, v = (a[0, 0, :n].view(mx.bfloat16) for a in slab.arrays)
    mean = mx.mean(query[0, :, -1], axis=0)
    rank = k[64 : n - 64] @ mean
    count = budget - 128
    if n >= 262144 and rank.size % 16 == 0 and rank.size // 16 >= count:
        # A single representative from each winning 16-position interval.
        buckets = rank.reshape(-1, 16)
        winners = take_top(mx.max(buckets, axis=-1), count)
        offsets = mx.argmax(mx.take(buckets, winners, axis=0), axis=1).astype(mx.int32)
        selected = winners * 16 + offsets
    else:
        selected = take_top(rank, count)
    indices = mx.concatenate(
        [mx.arange(64), mx.sort(selected) + 64, mx.arange(n - 64, n)]
    )
    kv = tuple(mx.take(x, indices, axis=0) for x in (k, v))
    mx.eval(kv, indices)
    return kv, np.asarray(indices).copy()


def choose(output, states, nodes):
    """Only walk edges that match the verifier. Each child owns a private tail."""
    if not nodes or len(states) != len(nodes):
        raise ValueError("Missing branch state")
    edges = {}
    for i, (parent, ids) in enumerate(nodes):
        if i == 0:
            if parent != -1 or not ids:
                raise ValueError("Missing root")
        elif not 0 <= parent < i or len(ids) != 1 or (parent, ids[0]) in edges:
            raise ValueError("Invalid proposal tree")
        else:
            edges[parent, ids[0]] = i
    row = 0
    scores = []
    while True:
        score = measure(output, output.norm(states[row]))
        scores.append(score)
        child = edges.get((row, score["token"]))
        if child is None:
            return scores, row
        row = child


class BranchReader(DynamicReader):
    """Propose a main path and alternative next tokens, then verify in one pass."""

    select_rows = staticmethod(history)

    def draft_nodes(self, cache, sparse, token, depth, breadth):
        local = []
        for (k, v), c in zip(sparse, cache, strict=True):
            kv = (
                mx.concatenate([k, c.tail[0]], axis=2),
                mx.concatenate([v, c.tail[1]], axis=2),
            )
            local.append(PagedCache(kv, c.offset))
        nodes = []
        parent = 0
        for step in range(depth):
            h = self.output.embed_tokens(mx.array([[token]], dtype=mx.int32))
            for i, c in enumerate(local):
                h = self.block(i)(h, mask=None, cache=c)
                if self.layers is None or i >= len(self.layers):
                    mx.eval(h)
            logits = self.output.embed_tokens.as_linear(self.output.norm(h)).reshape(-1)
            choices = mx.argsort(-logits)[: breadth if step == 0 else 1].tolist()
            first = len(nodes) + 1
            nodes.extend((parent, [x]) for x in choices)
            parent = first
            token = choices[0]
        return nodes

    def scan(self, workspace, cache, nodes, budget):
        n = self.archive.size
        states = [
            self.output.embed_tokens(mx.array([ids], dtype=mx.int32))
            for _, ids in nodes
        ]
        branches = [[] for _ in nodes]
        sparse, indices = [], []
        for layer, committed in enumerate(cache):
            block = self.block(layer)
            a = block.self_attn
            queries = []
            for idx, (parent, _) in enumerate(nodes):
                previous = committed if idx == 0 else branches[parent][layer]
                private = SimpleNamespace(offset=previous.offset, tail=previous.tail)
                queries.append(project(block, states[idx], private))
                branches[idx].append(private)
            pieces = [[] for _ in nodes]
            selected = []
            for head in range(2):
                workspace.load(self.archive, layer, head, n)
                group = slice(head * GROUP, (head + 1) * GROUP)
                if budget:
                    kv, picked = self.select_rows(
                        workspace.live, queries[0][:, group], n, budget
                    )
                    selected.append(kv)
                    indices.append(picked)
                for idx, q in enumerate(queries):
                    pair = branches[idx][layer].tail
                    pieces[idx].append(workspace.attend(q[:, group], a.scale, n, pair))
            if budget:
                compact = tuple(mx.stack(x)[None] for x in zip(*selected, strict=True))
                mx.eval(compact)
                sparse.append(compact)
            for idx, parts in enumerate(pieces):
                joined = (
                    mx.concatenate(parts, axis=1)
                    .transpose(0, 2, 1, 3)
                    .reshape(states[idx].shape)
                )
                h = states[idx] + a.o_proj(joined)
                states[idx] = h + block.mlp(block.post_attention_layernorm(h))
            mx.eval(states)
            del block, a
        scores, chosen = choose(self.output, states, nodes)
        return scores, branches[chosen], sparse, indices, chosen

    def generate(self, ids, steps, depth=1, breadth=2, budget=8192, *, on_tokens=None):
        n = self.archive.size
        if (
            not ids
            or steps < 1
            or len(ids) + steps - 1 > 512
            or depth < 0
            or breadth < 1
            or (depth and not 128 < budget <= n)
        ):
            raise ValueError("Invalid prompt, output length or proposal configuration")
        start = perf_counter()
        before = self.archive.bytes_read
        packed_before = getattr(self.archive, "packed_read", 0)
        cache = [SimpleNamespace(offset=n, tail=None) for _ in range(LAYERS)]
        scores, rounds = [], []
        sparse = None
        last = None
        with PrefetchHead(n + len(ids) + steps - 1) as slab:
            while len(scores) < steps:
                remain = steps - len(scores)
                root = [scores[-1]["token"]] if scores else ids
                nodes = [(-1, root)]
                t = perf_counter()
                if sparse and remain > 1:
                    nodes.extend(
                        self.draft_nodes(
                            cache, sparse, root[0], min(depth, remain - 1), breadth
                        )
                    )
                sparse = None
                draft_time = perf_counter() - t
                output, cache, sparse, indices, chosen = self.scan(
                    slab, cache, nodes, budget if depth and remain > 2 else 0
                )
                scores.extend(output)
                if any(c.offset != n + len(ids) + len(scores) - 1 for c in cache):
                    raise ValueError("Speculative suffix was committed incorrectly")
                if on_tokens is not None:
                    on_tokens(tuple(s["token"] for s in output))
                row = {
                    "nodes": [[parent, tok[0]] for parent, tok in nodes[1:]],
                    "selected": chosen,
                    "released": len(output),
                    "emitted_s": perf_counter() - start,
                    "draft_s": draft_time,
                }
                if indices and len(scores) + 1 < steps:
                    current = np.stack(indices).astype("<i4")
                    row["rows_sha256"] = sha256(current.tobytes()).hexdigest()
                    if last is not None:
                        row["new_rows"] = sum(
                            len(np.setdiff1d(a, b, assume_unique=True))
                            for a, b in zip(current, last, strict=True)
                        )
                    last = current
                rounds.append(row)
        elapsed = perf_counter() - start
        first = rounds[0]["emitted_s"]
        decoded = self.archive.bytes_read - before
        if decoded != len(rounds) * n * BYTES_PER_POSITION:
            raise ValueError("Wrong scan volume")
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
