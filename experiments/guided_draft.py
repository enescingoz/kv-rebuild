"""Draft from historical rows selected by the prompt. Verify at full width."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
from tokenizers import Tokenizer

from check_seek import N
from cone import Tape
from dense_archive import ForkLayer
from dense_batch import LayerView
from dense_draft import rollback, verified_length
from dense_heads import GROUP, project, split_step
from dense_reference import BLOCK, CONTEXT, QUESTIONS, digest, identity, measure
from experiment import encode
from first_reply import CheckedArchive
from full_reference import settings
from joined_batch import verify
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS
from packed_draft import verify_step
from packed_kv import codec
from prefetch_head import PrefetchHead
from staged_dense import decoder, head


def select(live, q, n, budget):
    """Approximate importance only for the proposal. All historical phases stay intact."""
    if (
        live.available != n
        or not 0 < budget <= n
        or q.ndim != 4
        or q.shape[1] != GROUP
        or q.shape[2] < 1
        or q.shape[3] != live.arrays[0].shape[-1]
    ):
        raise ValueError("Invalid selection geometry")
    k, v = (a[0, 0, :n].view(mx.bfloat16) for a in live.arrays)
    # Summing the six final query vectors before the product needs only
    # one vector of scores per KV head. No probabilities enter verification.
    query = mx.mean(q[0, :, -1].astype(mx.float32), axis=0).astype(k.dtype)
    logits = k @ query
    positions = mx.sort(mx.argpartition(-logits, budget - 1)[:budget])
    pieces = tuple(mx.take(x, positions, axis=0) for x in (k, v))
    # The workspace is mutable and will be reused for the next head.
    mx.eval(pieces)
    return pieces


class Collector(PrefetchHead):
    def start(self, budget):
        self.parts = []
        self.budget = budget
        self.select_s = 0.0

    def attend(self, q, scale, prefix, tail):
        if self.budget:
            if self.live.head != len(self.parts) % 2 or len(self.parts) >= 2 * LAYERS:
                raise ValueError("Expected one prompt at each head")
            t = perf_counter()
            self.parts.append(select(self.live, q, prefix, self.budget))
            self.select_s += perf_counter() - t
        return super().attend(q, scale, prefix, tail)

    def finish(self):
        if len(self.parts) != 2 * LAYERS:
            raise ValueError("Incomplete sparse cache")
        self.budget = 0
        result = [
            tuple(
                mx.stack(pair, axis=0)[None]
                for pair in zip(*self.parts[i : i + 2], strict=True)
            )
            for i in range(0, len(self.parts), 2)
        ]
        mx.eval(result)
        self.parts.clear()
        return result


def propose(path, output, rows, exact, first, count):
    """Fresh private tails start at the full absolute position on every attempt."""
    private = [SimpleNamespace(offset=c.offset, tail=c.tail) for c in exact]
    ids = [first]
    for _ in range(count):
        h = output.embed_tokens(mx.array([[ids[-1]]], dtype=mx.int32))
        for i, (pair, cache) in enumerate(zip(rows, private, strict=True)):
            block = decoder(path, i)
            q = project(block, h, cache)
            k, v = (
                mx.concatenate((s, t), axis=2)
                for s, t in zip(pair, cache.tail, strict=True)
            )
            y = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=block.self_attn.scale
            )
            z = h + block.self_attn.o_proj(y.transpose(0, 2, 1, 3).reshape(h.shape))
            h = z + block.mlp(block.post_attention_layernorm(z))
            mx.eval(h)
            del block, k, v
        logits = output.embed_tokens.as_linear(output.norm(h))
        ids.append(int(mx.argmax(logits, axis=-1).item()))
    return ids[1:]


def advance(caches, old_length, verified, guesses):
    keep = verified_length(verified, guesses)
    if any(c.offset != c.prefix + old_length + len(verified) for c in caches):
        raise ValueError("Wrong suffix width before rollback")
    if keep < len(verified):
        rollback(caches, old_length + keep)
    return verified[:keep]


def predict(path, output, archive, space, prompt, budget, steps, lookahead):
    n = archive.size
    view = LayerView(archive, n)
    exact = [ForkLayer(view, i, n) for i in range(LAYERS)]
    read, logical = archive.packed_read, archive.bytes_read
    space.start(budget)
    begin = perf_counter()
    scores = split_step(path, output, view, [exact], [prompt], scratch=space)
    first = perf_counter() - begin
    rows = space.finish()
    attempts = []
    while len(scores) < steps:
        old = len(prompt) + len(scores) - 1
        count = min(lookahead, steps - len(scores) - 1)
        known = scores[-1]["token"]
        t = perf_counter()
        guesses = propose(path, output, rows, exact, known, count)
        middle = perf_counter()
        states = [
            output.embed_tokens(mx.array([[token]], dtype=mx.int32))
            for token in [known, *guesses]
        ]
        for i, c in enumerate(exact):
            verify_step(decoder(path, i), states, c, archive, i, space)
        verified = [measure(output, output.norm(h)) for h in states]
        kept = advance(exact, old, verified, guesses)
        scores.extend(kept)
        attempts.append(
            {
                "drafted": len(guesses),
                "accepted": len(kept) - 1,
                "draft_s": middle - t,
                "verification_s": perf_counter() - middle,
            }
        )
    scans = len(attempts) + 1
    if (
        archive.packed_read - read != scans * archive.packed_bytes
        or archive.bytes_read - logical != scans * n * BYTES_PER_POSITION
        or any(c.offset != n + len(prompt) + steps - 1 for c in exact)
    ):
        raise ValueError("Incorrect scan volume or suffix")
    return scores, {
        "scans": scans,
        "packed_bytes": archive.packed_read - read,
        "seconds": perf_counter() - begin,
        "first_s": first,
        "selection_s": space.select_s,
        "rounds": attempts,
    }


def run(a):
    mx.set_cache_limit(8 << 20)
    config = settings(a.model)
    codec()
    report = json.loads(a.build.read_bytes())
    tape = Tape((a.directory / "history.qbc").read_bytes())
    n = report["tokens_verified"]
    if (
        tape.size != report["target_tokens"]
        or not BLOCK < n <= min(N, tape.size)
        or not 1 <= a.rows <= min(16384, n)
    ):
        raise ValueError("Unexpected tape or row limit")
    tokens = tape.read(0, n)
    info = identity(a.model, tape if n == tape.size else Tape.build([tokens]), tokens)
    if info != report["identity"]:
        raise ValueError("Prefix mismatch")
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    prompts = [encode(tok, q) for q in QUESTIONS]
    capacity = n + max(map(len, prompts)) + 3
    if capacity > CONTEXT and not a.extrapolate:
        raise ValueError("Use explicit --extrapolate")
    output = head(a.model)
    rows = []
    stats = []
    with ThreadPoolExecutor(4) as pool:
        archive = CheckedArchive(a.directory, report, pool, True)
        if archive.size != n:
            raise ValueError("Wrong archive length")
        with Collector(capacity, keys_only=n > 16 * CONTEXT) as space:
            for j, prompt in enumerate(prompts):
                result, cost = predict(
                    a.model, output, archive, space, prompt, a.rows, 4, 2
                )
                rows.append(
                    {
                        "prefix": n,
                        "input_tokens": len(prompt),
                        "question": j,
                        "scores": result,
                    }
                )
                stats.append(cost)
                print(j, cost["scans"], round(cost["seconds"], 2), flush=True)
    audit = json.loads(a.audit.read_bytes())
    verify(audit, report, digest(a.build), info, config, rows)
    return {
        "identity": info,
        "context": config,
        "extrapolated": capacity > CONTEXT,
        "build_sha256": digest(a.build),
        "audit_sha256": digest(a.audit),
        "code_sha256": digest(Path(__file__)),
        "matched": 4 * len(rows),
        "branches": rows,
        "requests": stats,
        "draft_positions_per_head": a.rows,
        "draft_bytes": a.rows * BYTES_PER_POSITION,
        "packed_bytes_per_scan": archive.packed_bytes,
        "packed_read": archive.packed_read,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("directory", "build", "audit", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--rows", type=int, default=8192)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--extrapolate", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new report path")
    result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
