"""Verify multiple speculative rows with the one-token MLX reduction order."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from branch_verify import BranchReader, choose, take_top
from dense_heads import GROUP
from grouped_metal import attention_rows, check_backend, finish_rows, qkv_rows


def paths(nodes, *, limit=16):
    """Each row contains only its ancestors and itself. Lengths exclude padding."""
    if limit not in (16, 32) or not 1 <= len(nodes) <= limit:
        raise ValueError("Invalid candidate count, including the root")
    table = []
    edges = set()
    for i, (parent, ids) in enumerate(nodes):
        invalid_parent = parent != -1 if i == 0 else not 0 <= parent < i
        if invalid_parent or len(ids) != 1 or (parent, ids[0]) in edges:
            raise ValueError("Invalid causal tree")
        edges.add((parent, ids[0]))
        table.append((table[parent] if i else []) + [i])
    lengths = [len(row) for row in table]
    return mx.array(
        [row + [0] * (max(lengths) - len(row)) for row in table], mx.int32
    ), lengths


def mass_history(slab, query, n, budget):
    """Rank the interior by summed attention across the six current query heads.

    Never use a speculative child's query to select the next draft cache.
    The preliminary group cut on large prefixes can discard some contenders.
    This approximation affects proposals only.
    """
    if not 128 < budget <= n:
        raise ValueError("Rows must cover the 128 anchors and at least one other key")
    k, v = (a[0, 0, :n].view(mx.bfloat16) for a in slab.arrays)
    q = query[0, :, -1]
    scores = q @ k[64 : n - 64].T
    rank = mx.sum(mx.softmax(scores * (128**-0.5), axis=-1, precise=True), axis=0)
    count = budget - 128
    if n > 262144 and rank.size % 16 == 0:
        groups = rank.reshape(-1, 16)
        big = min(groups.shape[0], max(count, 16384))
        starts = take_top(mx.max(groups, axis=-1), big)
        cut = mx.take(groups, starts, axis=0).reshape(-1)
        pos = take_top(cut, count)
        ids = mx.take(starts, pos // 16, axis=0) * 16 + pos % 16
    else:
        ids = take_top(rank, count)
    indices = mx.concatenate([mx.arange(64), mx.sort(ids) + 64, mx.arange(n - 64, n)])
    kv = tuple(mx.take(x, indices, axis=0) for x in (k, v))
    mx.eval(kv, indices)
    return kv, np.asarray(indices).copy()


def make_tails(committed, kv, path):
    """Gather the same causal path for both heads of each decoder layer."""
    return tuple(
        mx.concatenate(
            [
                mx.broadcast_to(old, (path.shape[0], *old.shape[1:])),
                mx.take(new, path, axis=0).transpose(0, 2, 1, 3),
            ],
            axis=2,
        )
        for old, new in zip(committed, kv, strict=True)
    )


class GroupedReader(BranchReader):
    """One disk scan per tree. A single GPU operation handles sibling queries."""

    select_rows = staticmethod(mass_history)

    def generate(self, ids, steps, depth=2, breadth=4, budget=8192, *, on_tokens=None):
        check_backend()
        if self.archive.size < 4096 or (depth and depth + breadth > 16):
            raise ValueError(
                "Grouped verification needs a 4K+ prefix and at most 16 nodes"
            )
        return super().generate(ids, steps, depth, breadth, budget, on_tokens=on_tokens)

    def scan(self, workspace, cache, nodes, budget):
        # The original multi-token prompt has its own, distinct reduction order.
        if cache[0].tail is None:
            return super().scan(workspace, cache, nodes, budget)
        n = self.archive.size
        width = len(nodes)
        path, lens = paths(nodes)
        base = cache[0].offset - n
        lengths = [base + t for t in lens]
        offsets = mx.array(lengths, mx.int32) + n - 1
        x = self.output.embed_tokens(mx.array([t[0] for _, t in nodes], dtype=mx.int32))
        tails = []
        sparse, indices = [], []
        for layer, committed in enumerate(cache):
            block = self.block(layer)
            q, k, v = qkv_rows(x, block, offsets)
            pair = make_tails(committed.tail, (k, v), path)
            tails.append(pair)
            selected = []
            pieces = []
            for head in range(2):
                workspace.load(self.archive, layer, head, n)
                qh = q[:, head * GROUP : (head + 1) * GROUP]
                kh, vh = [z[0, 0, :n].view(mx.bfloat16) for z in workspace.live.arrays]
                y = attention_rows(
                    qh, kh, vh, pair[0][:, head], pair[1][:, head], lengths
                )
                if budget:
                    mx.async_eval(y)
                    kv, idx = self.select_rows(
                        workspace.live, qh[:1, :, None, :], n, budget
                    )
                    indices.append(idx)
                    selected.append(kv)
                # The prefetcher may overwrite both buffers at the next load.
                mx.eval(y)
                mx.synchronize()
                pieces.append(y)
            if budget:
                compact = tuple(
                    mx.stack(parts)[None] for parts in zip(*selected, strict=True)
                )
                mx.eval(compact)
                sparse.append(compact)
            x = finish_rows(x, mx.concatenate(pieces, axis=1), block)
            mx.eval(x, pair)
            del block
        scores, chosen = choose(
            self.output, [x[i][None, None] for i in range(width)], nodes
        )
        length = lengths[chosen]
        updated = [
            SimpleNamespace(
                offset=n + length,
                tail=tuple(
                    mx.contiguous(a[chosen : chosen + 1, :, :length]) for a in p
                ),
            )
            for p in tails
        ]
        mx.eval([e.tail for e in updated])
        return scores, updated, sparse, indices, chosen
