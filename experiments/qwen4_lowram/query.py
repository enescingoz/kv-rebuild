"""Ask a text question after a saved Qwen4 prefix without running prefill again."""

import argparse
import json
import resource
import time
from pathlib import Path

import mlx.core as mx

from footprint import peak_bytes

from .build import log
from .corpus import ANCHORS, LIMIT, STOP, ask, encoder, question
from .experts import SelectedExperts
from .history import LAYERS, report_path, save_json, sha
from .reader import History, selected_attention
from .weights import MODEL, REVISION, Store, digest


def run(
    net, st, cc, enc, prompt, limit, *, resident_meter=None, inputs=None, emit=None
):
    """Generate with the same timing and digest checks for both cache layouts.

    A resident control has all KV in memory and reports only newly fetched
    experts via its own meter. The normal reader records both kinds of I/O.
    """
    paged = resident_meter is None
    ids = ask(enc, prompt) if inputs is None else inputs
    if cc[3].offset + len(ids) + limit - 1 > LIMIT:
        raise ValueError("Insufficient room for this question and token limit")
    steps = []
    visible = []
    started = time.perf_counter()
    for i in range(limit):
        before = st.read if paged else resident_meter()
        reused = getattr(st, "reused_bytes", 0)
        if paged:
            prior = sum(cc[j].bytes for j in LAYERS)
            calls = sum(cc[j].calls for j in LAYERS)
        t = time.perf_counter()
        output = net(
            mx.array(ids, dtype=mx.int32)[None],
            cache=cc,
            # A fresh language wrapper has no cached rotary delta. Starting
            # from position zero on reopen changes a multi-token question.
            position_ids=mx.arange(
                cc[3].offset, cc[3].offset + len(ids), dtype=mx.int32
            )[None],
            return_hidden=True,
            logits_to_keep=1,
        )
        scores = output.logits[:, -1:]
        hidden = output.hidden_states[0][:, -1:]
        token = int(mx.argmax(scores).item())
        if not mx.all(mx.isfinite(scores)).item():
            raise ArithmeticError("Non-finite logits")
        if paged and sum(cc[j].calls for j in LAYERS) - calls != len(LAYERS):
            raise RuntimeError("Expected one dynamic KV selection per QSA layer")
        step = {
            "token": token,
            "stop": token in STOP,
            "offset": cc[3].offset,
            "logits_sha256": digest(scores),
            "hidden_sha256": digest(hidden),
            "kv_bytes": sum(cc[j].bytes for j in LAYERS) - prior if paged else 0,
            "expert_bytes": (st.read if paged else resident_meter()) - before,
            "forward_seconds": time.perf_counter() - t,
            "elapsed": time.perf_counter() - started,
        }
        if getattr(st, "expert_slots", 0):
            step["expert_file_bytes"] = step["expert_bytes"]
            step["expert_bytes"] += st.reused_bytes - reused
        steps.append(step)
        if step["stop"]:
            break
        visible.append(token)
        if emit is not None:
            emit(token)
        ids = [token]
    return finish(steps, visible, started, enc, prompt, cc, paged)


def finish(steps, visible, started, enc, prompt, cc, paged):
    answer = enc.decode(visible)
    total = time.perf_counter() - started
    after = None
    if len(visible) > 1:
        after = (len(visible) - 1) / (
            steps[len(visible) - 1]["elapsed"] - steps[0]["elapsed"]
        )
    return {
        "prompt": prompt,
        "answer": answer,
        "visible_tokens": len(visible),
        "first_seconds": steps[0]["elapsed"],
        "seconds": total,
        "steps": steps,
        "decode_visible_per_s": after,
        "overall_visible_per_s": len(visible) / total,
        "max_kv_span": max(cc[i].max_span for i in LAYERS) if paged else cc[3].offset,
    }


def load_network(model, root, workers=0, *, expert_slots=0):
    if expert_slots and not workers:
        raise ValueError("Enable direct reads with --workers to cache experts")
    if workers:
        from .parallel import ParallelExperts, ParallelStore

        st = ParallelStore(model, root, workers=workers, expert_slots=expert_slots)
        route = ParallelExperts
    else:
        st = Store(model, root)
        route = SelectedExperts
    net = st.model([st.layer(i, route) for i in range(40)])
    net.eval()
    if net._supports_batch_invariant_decode():
        raise RuntimeError("Unexpected native decode path")
    return st, net


def add_reader_options(parser):
    parser.add_argument(
        "--expert-slots",
        type=int,
        default=0,
        help="Original expert rows cached per layer, 0 disables caching (requires --workers)",
    )
    parser.add_argument(
        "--index",
        choices=("native", "fused", "audit"),
        default="native",
        help="Use the stock QSA scorer, score from BF16 on M5, or compare both paths",
    )


def reader(model, root, n, workers=0, *, index="native", expert_slots=0):
    st, net = load_network(model, root, workers, expert_slots=expert_slots)
    if index != "native":
        from .decode_index import install

        if index not in {"fused", "audit"}:
            raise ValueError("Invalid index implementation")
        for i in LAYERS:
            install(net.model.layers[i].self_attn.indexer, audit=index == "audit")
    return st, net, History(root, n, io=st if workers else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--at", type=int, required=True)
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--colors", nargs="+", choices=[x[1] for x in ANCHORS])
    p.add_argument("--question", action="append")
    p.add_argument(
        "--question-file", type=Path, help="Prefix-bound questions, without answers"
    )
    p.add_argument("--wide", action="store_true")
    p.add_argument(
        "--workers",
        type=int,
        default=0,
        help="1–16 for direct parallel reads, 0 for plain Python",
    )
    add_reader_options(p)
    args = p.parse_args()
    if args.question_file:
        from .history import read_report
        from .probes import verify_prompts

        if args.colors or args.question:
            p.error("Use --question-file on its own")
        if args.question_file.resolve() == args.output.resolve():
            p.error("Choose a separate output file")
        token_digest = read_report(args.root, args.at)["tokens"]["sha256"]
        args.question = verify_prompts(
            json.loads(args.question_file.read_bytes()), args.at, token_digest
        )
    if args.limit < 1:
        p.error("Positive token limit required")
    start = time.perf_counter()
    mx.set_cache_limit(16 << 20)
    enc = encoder(args.model)
    st, net, source = reader(
        args.model,
        args.root,
        args.at,
        args.workers,
        index=args.index,
        expert_slots=args.expert_slots,
    )
    results = []
    report = {
        "prefix": args.at,
        "model": MODEL,
        "revision": REVISION,
        "prefix_sha256": source.report["tokens"]["sha256"],
        "checkpoint_sha256": sha(report_path(args.root, args.at).read_bytes()),
        "compact": not args.wide,
        "workers": args.workers,
        "index": args.index,
        "expert_slots": args.expert_slots,
        "limit": args.limit,
        "core_bytes": st.read,
        "setup_seconds": time.perf_counter() - start,
        "architecture": mx.device_info()["architecture"],
        "results": results,
    }
    log("ready", round(report["setup_seconds"], 3), "s")
    tests = [(question(c), s) for _, c, s in ANCHORS if c in (args.colors or [])]
    tests.extend((text, None) for text in (args.question or []))
    if not tests:
        tests = [(question("emerald"), "Halley")]
    try:
        with selected_attention():
            for prompt, expected in tests:
                cache = source.new(compact=not args.wide)
                result = run(net, st, cache, enc, prompt, args.limit)
                if expected is not None:
                    result["expected"] = expected
                    result["station_match"] = (
                        result["answer"].strip().strip("*").casefold()
                        == expected.casefold()
                    )
                results.append(result)
                log(
                    repr(result["answer"]),
                    len(result["steps"]),
                    "steps",
                    round(result["seconds"], 3),
                    "s",
                )
                del cache
                report["peak_process_bytes"] = peak_bytes()
                report["peak_resident_bytes"] = resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss
                report["peak_mlx_bytes"] = mx.get_peak_memory()
                report["embedding_row_bytes"] = getattr(st, "embedding_bytes", 0)
                save_json(args.output, report)
    finally:
        st.close()


if __name__ == "__main__":
    main()
