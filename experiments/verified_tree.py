"""Greedy dense decoding with proposals from a completed same-history request."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

from check_seek import N
from cone import Tape
from dense_archive import ForkLayer
from dense_batch import LayerView
from dense_heads import GROUP, project, split_step
from dense_reference import BLOCK, CONTEXT, QUESTIONS, digest, identity, measure
from experiment import encode
from first_reply import CheckedArchive, ReplayCheck
from full_reference import settings
from joined_batch import generate, verify
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS
from packed_kv import codec
from staged_dense import decoder, head


def suggestions(previous):
    """Each starting position suggests up to three tokens. Share common prefixes."""
    if len(previous) != 4 or not all(type(t) is int and t >= 0 for t in previous):
        raise ValueError("Expected a previous four-token completion")
    seq = tuple(previous) * 2
    return [()] + sorted(
        {seq[i : i + width] for width in (1, 2, 3) for i in range(4)},
        key=lambda s: (len(s), s),
    )


def accept(paths, score):
    """Only a matching child can extend the authoritative prediction."""
    nodes = set(paths)
    key = ()
    answers = []
    while key in nodes:
        verified = score(key)
        answers.append(verified)
        child = key + (verified["token"],)
        if child not in nodes:
            return answers, key
        key = child
    raise ValueError("No root")


def tree_step(path, output, view, space, paths, inputs):
    """Project each node at its own offset and keep immutable tails for siblings."""
    states = {}
    caches = {}
    for j, prompt in inputs.items():
        for p in paths:
            tokens = list(prompt) if not p else [p[-1]]
            states[j, p] = output.embed_tokens(mx.array(tokens, dtype=mx.int32)[None])
            caches[j, p] = []
    for i in range(LAYERS):
        block = decoder(path, i)
        attn = block.self_attn
        projections = {}
        pieces = {k: [] for k in states}
        for k, x in states.items():
            j, p = k
            cache = copy(caches[j, p[:-1]][i]) if p else ForkLayer(view, i, view.end)
            # project() concatenates immutable tensors and never edits the parent's tuple.
            projections[k] = project(block, x, cache)
            caches[k].append(cache)
        for h in (0, 1):
            space.load(view.archive, i, h, view.end)
            for k, q in projections.items():
                group = q[:, h * GROUP : (h + 1) * GROUP]
                pieces[k].append(
                    space.attend(group, attn.scale, view.end, caches[k][i].tail)
                )
        for k, x in states.items():
            joined = (
                mx.concatenate(pieces[k], axis=1).transpose(0, 2, 1, 3).reshape(x.shape)
            )
            z = x + attn.o_proj(joined)
            states[k] = z + block.mlp(block.post_attention_layernorm(z))
            mx.eval(states[k])
        del block, attn
        if (i + 1) % 7 == 0:
            print("candidate layer", i + 1, flush=True)
    scores = {}
    selected = {}
    for j in inputs:

        def assess(p, index=j):
            return measure(output, output.norm(states[index, p]))

        scores[j], leaf = accept(paths, assess)
        selected[j] = caches[j, leaf]
        if any(c.offset != view.end + len(inputs[j]) + len(leaf) for c in selected[j]):
            raise ValueError("Wrong retained suffix")
    return scores, selected


def propose(path, output, archive, space, warm, prompts):
    paths = suggestions(warm)
    view = LayerView(archive, archive.size)
    read = archive.packed_read
    logical = archive.bytes_read
    start = perf_counter()
    scores, tails = tree_step(path, output, view, space, paths, prompts)
    first = perf_counter() - start
    advances = {k: len(v) - 1 for k, v in scores.items()}
    passes = 1
    while any(len(v) < 4 for v in scores.values()):
        active = [j for j in prompts if len(scores[j]) < 4]
        extra = split_step(
            path,
            output,
            view,
            [tails[j] for j in active],
            [[scores[j][-1]["token"]] for j in active],
            scratch=space,
        )
        for j, pred in zip(active, extra, strict=True):
            scores[j].append(pred)
        passes += 1
    elapsed = perf_counter() - start
    if (
        passes != 4 - min(advances.values())
        or archive.packed_read - read != passes * archive.packed_bytes
        or archive.bytes_read - logical != passes * archive.size * BYTES_PER_POSITION
    ):
        raise ValueError("Unexpected scan count")
    branches = [
        {
            "prefix": archive.size,
            "question": j,
            "input_tokens": len(prompts[j]),
            "scores": scores[j],
        }
        for j in sorted(prompts)
    ]
    return branches, {
        "states_per_question": len(paths),
        "passes": passes,
        "accepted_proposals": advances,
        "packed_bytes": archive.packed_read - read,
        "first_pass_s": first,
        "total_s": elapsed,
    }


def run(args):
    begin = perf_counter()
    mx.set_cache_limit(8 << 20)
    config = settings(args.model)
    codec()
    report = json.loads(args.build.read_bytes())
    tape = Tape((args.directory / "history.qbc").read_bytes())
    n = report["tokens_verified"]
    if tape.size != report["target_tokens"] or not BLOCK < n <= min(N, tape.size):
        raise ValueError("Wrong tape")
    tokens = tape.read(0, n)
    info = identity(
        args.model, tape if n == tape.size else Tape.build([tokens]), tokens
    )
    if info != report["identity"]:
        raise ValueError("Prefix mismatch")
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    prompts = {i: encode(tok, q) for i, q in enumerate(QUESTIONS)}
    capacity = n + max(map(len, prompts.values())) + 3
    if capacity > CONTEXT and not args.extrapolate:
        raise ValueError("Use explicit --extrapolate")
    output = head(args.model)
    setup = perf_counter() - begin
    tail = tokens[-BLOCK:].tolist()
    with ThreadPoolExecutor(4) as pool:
        archive = CheckedArchive(args.directory, report, pool, True)
        if archive.size != n:
            raise ValueError("Wrong end")
        with ReplayCheck(capacity, keys_only=n > 16 * CONTEXT) as workspace:
            warm, costs = generate(
                args.model,
                output,
                archive,
                workspace,
                {0: prompts.pop(0)},
                tail,
                4,
                report["segments"][-1]["last"],
            )
            previous = [p["token"] for p in warm[0]["scores"]]
            print("warm complete", round(sum(costs), 2), flush=True)
            rows, stats = propose(
                args.model, output, archive, workspace, previous, prompts
            )
            print(
                "candidate verification complete",
                stats["passes"],
                round(stats["total_s"], 2),
                flush=True,
            )
        del workspace
        mx.clear_cache()
        build_sha = digest(args.build)
        reference = None
        if args.audit:
            reference = json.loads(args.audit.read_bytes())
            verify(reference, report, build_sha, info, config, warm + rows)
        else:
            # This fallback is an order-preserving numerical control. It does
            # not replace the from-zero independent stock-layer audit.
            fresh = CheckedArchive(args.directory, report, pool, True)
            with ReplayCheck(capacity, keys_only=n > 16 * CONTEXT) as workspace:
                direct, times = generate(
                    args.model,
                    output,
                    fresh,
                    workspace,
                    prompts,
                    tail,
                    4,
                    report["segments"][-1]["last"],
                )
            if rows != direct:
                raise ValueError("Changed score or prediction")
            reference = {"direct_s": times}
    return {
        "identity": info,
        "context": config,
        "extrapolated": capacity > CONTEXT,
        "setup_s": setup,
        "warmup_s": costs,
        "warmup_scans": 4,
        "total_packed_bytes": archive.packed_read,
        "packed_bytes_per_scan": archive.packed_bytes,
        "verification": stats,
        "matched_target_predictions": 8,
        "branches": warm + rows,
        "control": "independent_stock_layers" if args.audit else "same_archive_direct",
        "direct_s": reference.get("direct_s"),
        "audit_sha256": digest(args.audit) if args.audit else None,
        "build_sha256": build_sha,
        "code_sha256": digest(Path(__file__)),
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("directory", "build", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--audit", type=Path)
    p.add_argument("--extrapolate", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("Output exists")
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
