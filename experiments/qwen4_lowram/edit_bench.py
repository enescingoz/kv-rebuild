"""Measure a complete Qwen4 reply with fresh scratch state and no answer key."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import mlx.core as mx

from footprint import peak_bytes

from . import query, verified_chat
from .corpus import END, START, encoder
from .decode_index import install
from .edit_cases import CASES, prompt
from .edit_lookup import EditLookup
from .history import LAYERS, read_tokens, save_json, sha
from .metrics import process_io
from .paired import native_head
from .prefill import tile_selector
from .reader import History, selected_attention
from .rewind_report import prediction_hash
from .turns import Stream, input_hash, turn_input
from .weights import REVISION, digest

METHODS = ("serial", "mtp", "lookup", "edit")


def summary(result):
    steps = result["steps"]
    if len(steps) < 3 or not steps[-1]["stop"] or any(s["stop"] for s in steps[:-1]):
        raise ArithmeticError("Expected a complete, nonempty answer ending in one stop")
    rounds = result.get("rounds", [])
    counts = [0] * 8
    for r in rounds:
        counts[r["kept"] - 1] += 1
    if not rounds:
        counts[0] = len(steps) - 1
    after = steps[1:]
    return {
        "first_seconds": steps[0]["elapsed"],
        "last_visible_seconds": steps[-2]["elapsed"],
        "seconds": result["seconds"],
        "visible": result["visible_tokens"],
        "predictions": len(steps),
        "prediction_sha256": prediction_hash(steps),
        "text_sha256": sha(result["answer"].encode()),
        "tokens_sha256": input_hash([s["token"] for s in steps]),
        "commits_by_length": counts,
        "evaluated": sum(len(r["kv_bytes"]) for r in rounds) if rounds else len(after),
        "decode_expert_bytes": sum(r["expert_file_bytes"] for r in rounds)
        if rounds
        else sum(s.get("expert_file_bytes", s["expert_bytes"]) for s in after),
        "decode_kv_bytes": sum(r["kv_union_bytes"] for r in rounds)
        if rounds
        else sum(s["kv_bytes"] for s in after),
        "decode_tok_s": result["decode_visible_per_s"],
        "end_to_end_tok_s": result["overall_visible_per_s"],
    }


def cache_digest(cache, paged):
    # Compare the finite suffix, not unused native KV capacity.
    signatures = []
    for i, c in enumerate(cache):
        if i not in LAYERS:
            signatures.extend(digest(x) for x in c.cache)
        else:
            end = c.offset - (c.base if paged else 0)
            signatures.extend(digest(x[:, :, :end]) for x in (c.keys, c.values))
            signatures.append(digest(c.index_keys[:, :end]))
            if not paged:
                signatures.append(digest(c.index_position_ids))
            if c.index_block_keys is not None:
                signatures.append(digest(c.index_block_keys))
    return sha(json.dumps(signatures).encode())


def bench(args, store, net, enc):
    task = prompt(args.case)
    paged = args.root is not None
    if paged:
        history = History(args.root, 524288, io=store)
        cache = history.new()
        prefix_hash = sha(read_tokens(args.root, history.report["tokens"]))
    else:
        cache = net.make_cache()
        prefix_hash = sha(b"")
    if args.tile:
        for i in LAYERS:
            tile_selector(net.model.layers[i].self_attn.indexer, args.tile)
    store.kv_slots = args.kv_slots
    if args.method != "serial":
        for i in LAYERS:
            install(net.model.layers[i].self_attn.indexer)
    draft = native_head(store, net) if args.method == "mtp" else None
    output = []
    stream = Stream(enc, output.append)
    prefix = cache[3].offset
    disk = process_io()
    started = time.perf_counter()
    ids = turn_input(enc, task) if paged else START + enc.encode_ordinary(task) + END
    if args.method == "serial":
        result = query.run(
            net,
            store,
            cache,
            enc,
            task,
            1024,
            inputs=ids,
            emit=stream,
            resident_meter=None if paged else lambda: store.read,
        )
    else:
        lookup = (
            EditLookup(enc, task, learn=args.method == "edit")
            if draft is None
            else None
        )
        result = verified_chat.run(
            net,
            store,
            cache,
            enc,
            task,
            1024,
            inputs=ids,
            emit=stream,
            draft=draft,
            head="dual",
            lookup=lookup,
        )
    stream.finish()
    duration = time.perf_counter() - started
    disk = process_io().since(disk)
    peak = peak_bytes()
    if (
        "".join(output) != result["answer"]
        or cache[3].offset != prefix + len(ids) + len(result["steps"]) - 1
    ):
        raise ArithmeticError("Stream, response and committed cache disagree")
    return {
        "case": args.case,
        "method": args.method,
        "slots": args.slots,
        "kv_slots": args.kv_slots,
        "tile": args.tile,
        "kv_reused_bytes": store.hot_bytes,
        "model_revision": REVISION,
        "mlx": mx.__version__,
        "architecture": mx.device_info()["architecture"],
        "prompt_sha256": sha(task.encode()),
        "prefix_sha256": prefix_hash,
        "input_sha256": input_hash(ids),
        "input_tokens": len(ids),
        "prefix": prefix,
        "cache_sha256": cache_digest(cache, paged),
        "peak_bytes": peak,
        "wall_seconds": duration,
        "process_read_bytes": disk.read_bytes,
        "process_write_bytes": disk.write_bytes,
        "logical_writes": disk.logical_writes,
        **summary(result),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--root",
        type=Path,
        help="Prepared 524,288-token synthetic history. Omit for an empty chat.",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--case", choices=CASES, required=True)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--slots", type=int, choices=(0, 16, 24, 32), default=0)
    p.add_argument("--tile", type=int, choices=(0, 64, 128), default=0)
    p.add_argument(
        "--kv-slots", type=int, choices=(0, 1024, 2048, 4096, 6144, 8192), default=0
    )
    args = p.parse_args()
    if args.tile and (not args.root or args.case not in ("rename", "validation")):
        p.error("Prompt tiling needs an aligned prepared edit case")
    if args.kv_slots and not args.root:
        p.error("Block reuse requires a disk history")
    if args.output.exists():
        p.error("Choose a new report file")
    mx.set_cache_limit(384 << 20)
    enc = encoder(args.model)
    with tempfile.TemporaryDirectory() as tmp:
        store, net = query.load_network(args.model, tmp, 16, expert_slots=args.slots)
        try:
            with selected_attention():
                r = bench(args, store, net, enc)
            save_json(args.output, r)
            print(
                r["prefix"],
                r["case"],
                r["method"],
                r["slots"],
                r["predictions"],
                round(r["decode_tok_s"], 2),
                round(r["peak_bytes"] / 1e9, 2),
                r["prediction_sha256"][:10],
                r["cache_sha256"][:10],
                flush=True,
            )
        finally:
            store.close()


if __name__ == "__main__":
    main()
