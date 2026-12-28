"""Fresh or resumed Qwen4 chat with an append-only disk prefix."""

import argparse
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from footprint import peak_bytes

from .build import exclusive, recurrent
from .chat import questions, write
from .corpus import END, START, encoder
from .history import LAYERS, append, check_span, packed, path_for, save_json, sha
from .metrics import process_io
from .prefill import array_from_file
from .query import load_network, run
from .reader import SelectedCache, selected_attention
from .turns import Stream, turn_input
from .weights import REVISION, empty_cache, raw

CAP = 524288
MIN_DISK = 4096


def aligned(n):
    return n - n % 4 if n >= MIN_DISK else 0


def restore(root, store, *, verify=False, net=None):
    meta = root / "live.json"
    if not meta.exists():
        return [empty_cache(i) for i in range(40)], [], None, 0
    record = json.loads(meta.read_text())
    if record["version"] not in (2, 3) or record["revision"] != REVISION:
        raise ValueError("Incompatible live checkpoint")
    slot = record["slot"]
    if slot not in (0, 1):
        raise ValueError("Invalid slot")
    if record["version"] == 3:
        from .live_journal import recover

        state = recover(root, record, net)
    else:
        path = root / f"live-{slot}.safetensors"
        if sha(path.read_bytes()) != record["sha256"]:
            raise ValueError("Damaged live snapshot")
        state = mx.load(str(path))
    ids = np.asarray(state["ids"]).tolist()
    n = len(ids)
    if n != record["count"] or not 0 < n <= CAP:
        raise ValueError("Bad session length")
    base = aligned(n)
    if verify:
        cursor = 0
        for span in record["spans"]:
            if span["start"] != cursor or not cursor < span["end"] <= base:
                raise ValueError("Invalid extent")
            for i in LAYERS:
                for kind in ("kv", "pool"):
                    check_span(root, i, kind, cursor, span["end"], span[f"{i}.{kind}"])
            cursor = span["end"]
        if cursor != base:
            raise ValueError("Missing disk span")
    history = SimpleNamespace(io=store, n=base, maps={}, pool={})
    cache = []
    for i in range(40):
        if i not in LAYERS:
            cache.append(recurrent(i, state))
            continue
        if base:
            history.maps[i] = path_for(root, i, "kv")
            if history.maps[i].stat().st_size < base * 2048:
                raise ValueError("Incomplete live KV")
            history.pool[i] = array_from_file(
                path_for(root, i, "pool"), (1, 1, base // 4, 128)
            )
            c = SelectedCache(history, i, compact=True)
            c.offset = n
            if n > base:
                c.keys, c.values, c.index_keys = (state[f"{i}.{j}"] for j in range(3))
        else:
            c = empty_cache(i)
            c.state = tuple(state[f"{i}.{j}"] for j in range(4))
            # Legacy snapshots omit this derived table. Native Qwen builds
            # it lazily. A new snapshot preserves the exact number of groups
            # already pooled, which can be less than n // 4.
            if f"{i}.pool" in state:
                pool = state[f"{i}.pool"]
                if (
                    pool.ndim != 4
                    or pool.shape[:2] != (1, 1)
                    or pool.shape[2] > n // 4
                    or pool.shape[3] != 128
                    or pool.dtype != mx.bfloat16
                ):
                    raise ValueError("Invalid resident QSA pool")
                c.index_block_keys = pool
                c.index_block_ratio = 4
        cache.append(c)
    mx.eval(state, history.pool)
    if "pending" in state and int(state["pending"].item()) != record["pending"]:
        raise ValueError("Bad pending token")
    return cache, ids, record["pending"], slot


def checkpoint(root, store, cache, ids, pending, slot, staged=(), *, journal=None):
    """Commit the manifest last. A failed write only leaves an unused suffix."""
    n = len(ids)
    end = aligned(n)
    with ThreadPoolExecutor(max_workers=2) as writer:
        spans = list(staged)
        updated, state = _spill(root, store, cache, n, end, writer, spans)
    state["ids"] = mx.array(ids, dtype=mx.int32)
    state["pending"] = mx.array([pending], dtype=mx.int32)
    manifest = root / "live.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    spans = previous.get("spans", []) + spans
    if journal is not None:
        from .live_journal import compact

        if compact(root, previous, spans, state, journal, slot, bool(end)):
            return updated, slot

    target = 1 - slot
    file = root / f"live-{target}.safetensors"
    mx.save_safetensors(str(file), state)
    with file.open("rb") as f:
        os.fsync(f.fileno())
        checksum = sha(f.read())
    save_json(
        root / "live.json",
        {
            "spans": spans,
            "version": 2,
            "revision": REVISION,
            "count": n,
            "slot": target,
            "pending": pending,
            "sha256": checksum,
        },
    )
    # Never unlink any log that the current manifest can still reference.
    if previous.get("version") == 3:
        for index in range(len(previous["steps"])):
            (root / f"live-step-{index}.safetensors").unlink(missing_ok=True)
    return updated, target


def _spill(root, store, cache, n, end, writer, spans):
    # Provisional blocks are invisible until a reply publishes the manifest.
    committed = getattr(cache[3], "base", 0)
    if spans and spans[-1]["end"] != committed:
        raise ValueError("Non-contiguous spill")
    if not spans:
        manifest = root / "live.json"
        old = json.loads(manifest.read_text())["spans"] if manifest.exists() else []
        if (old[-1]["end"] if old else 0) != committed:
            raise ValueError("Stale session")
    jobs = {}
    history = SimpleNamespace(io=store, n=end, maps={}, pool={})
    state = {}
    updated = list(cache)
    for i, c in enumerate(cache):
        if i not in LAYERS:
            for j, value in enumerate(c.cache):
                state[f"{i}.{j}"] = value
            continue
        if c.offset != n:
            raise ValueError("Token tape and cache disagree")
        if not end:
            for j, value in enumerate(c.state[:4]):
                state[f"{i}.{j}"] = value
            if c.index_block_keys is not None and c.index_block_ratio == 4:
                state[f"{i}.pool"] = c.index_block_keys
            continue
        start = getattr(c, "base", 0)
        if start != committed or end <= start:
            raise ValueError("Refusing to overwrite saved history")
        length = end - start
        if c.index_block_keys.shape[2] != end // 4:
            raise ValueError("Incomplete block index")
        kv = packed(raw(c.keys[:, :, :length]), raw(c.values[:, :, :length]))
        pool = c.index_block_keys
        jobs[f"{i}.kv"] = writer.submit(append, root, i, "kv", start, end, [kv])
        jobs[f"{i}.pool"] = writer.submit(
            append, root, i, "pool", start, end, [raw(pool[:, :, start // 4 :]).copy()]
        )
        history.maps[i] = path_for(root, i, "kv")
        history.pool[i] = pool
        nxt = SelectedCache(history, i, compact=True)
        nxt.offset = n
        if n > end:
            # Copy the incomplete group so it cannot pin the entire old tail.
            tail = (
                c.keys[:, :, length : n - start],
                c.values[:, :, length : n - start],
                c.index_keys[:, length : n - start],
            )
            saved = [mx.array(raw(x).copy()).view(x.dtype) for x in tail]
            nxt.keys, nxt.values, nxt.index_keys = saved
            for j, value in enumerate(saved):
                state[f"{i}.{j}"] = value
        updated[i] = nxt
    if jobs:
        spans.append(
            dict(start=committed, end=end, **{k: v.result() for k, v in jobs.items()})
        )
    return updated, state


def chunk_size(start, remaining):
    """Reserve a final prompt for generation, including assistant framing."""
    width = min(2048, max(128, (1 << 26) // max(1, start)))
    return min(width, remaining - 16) if remaining > width else 0


def prefill(root, store, net, cache, tape, ids, staged):
    """Consume long messages up to the final chunk without adding turn delimiters."""
    done = 0
    while True:
        # Bound the native indexer's prompt rows times historical blocks.
        count = chunk_size(len(tape), len(ids) - done)
        if not count:
            break
        chunk = ids[done : done + count]
        start = len(tape)
        out = net(
            mx.array([chunk], dtype=mx.int32),
            cache=cache,
            position_ids=mx.arange(start, start + count, dtype=mx.int32)[None],
            return_hidden=True,
            logits_to_keep=1,
        )
        mx.eval(out.logits)
        if not mx.all(mx.isfinite(out.logits)).item():
            raise ArithmeticError("Non-finite prompt scores")
        tape.extend(chunk)
        done += count
        n = len(tape)
        if n >= MIN_DISK:
            with ThreadPoolExecutor(max_workers=2) as writer:
                cache, _ = _spill(root, store, cache, n, aligned(n), writer, staged)
        print(f"Processed {done:,}/{len(ids):,} prompt tokens", flush=True)
    return cache, ids[done:]


def messages(prompts):
    for text in questions(prompts):
        if prompts:
            yield text
            continue
        try:
            if text == "/paste":
                text = subprocess.check_output(["/usr/bin/pbpaste"]).decode("utf-8")
            elif text.startswith("/file "):
                text = Path(text[6:].strip()).expanduser().read_bytes().decode("utf-8")
        except (OSError, UnicodeError, subprocess.CalledProcessError) as exc:
            print(f"Cannot read message: {exc}")
            continue
        if text.strip():
            yield text


def benchmark_result(row, prefix, workers, peak):
    steps = [(s["token"], s["hidden_sha256"], s["logits_sha256"]) for s in row["steps"]]
    return {
        "prefix": prefix,
        "workers": workers,
        "peak_bytes": peak,
        "predictions": len(steps),
        "decode_tok_s": row["decode_visible_per_s"],
        "prediction_sha256": sha(json.dumps(steps).encode()),
    }


def session(args):
    tic = time.monotonic()
    mx.set_cache_limit(384 << 20)
    enc = encoder(args.model)
    store, net = load_network(
        args.model, args.root, args.workers, expert_slots=args.expert_slots
    )
    try:
        store.kv_slots = args.kv_slots
        cache, tape, pending, slot = restore(
            args.root, store, verify=args.verify, net=net
        )
        if len(tape) + int(pending is not None) > args.context:
            raise ValueError(
                "Saved session exceeds --context. Choose a larger limit or a fresh session."
            )
        draft = None
        if args.mtp or args.edit:
            from .decode_index import install
            from .edit_lookup import EditLookup
            from .paired import native_head
            from .verified_chat import run as paired

            for i in LAYERS:
                install(net.model.layers[i].self_attn.indexer)

        print(
            f"Qwen4 · {len(tape):,}/{args.context:,} · {time.monotonic() - tic:.2f}s setup · /paste · /file PATH · /quit",
            flush=True,
        )
        with selected_attention():
            for message in messages(args.prompt):
                if args.io:
                    start_io = process_io()
                    start_hits = store.hot_bytes
                submitted = time.monotonic()
                ids = (
                    START + enc.encode_ordinary(message) + END
                    if not tape
                    else turn_input(enc, message, pending)
                )
                if len(tape) + len(ids) + args.limit > args.context:
                    if args.prompt:
                        raise ValueError("Input exceeds turn or session limit")
                    print("Message too long for this turn or remaining context.")
                    continue
                if (
                    shutil.disk_usage(args.root).free
                    < 2_000_000_000 + (len(ids) + args.limit) * 22000
                ):
                    raise OSError("Keep at least 2 GB free")
                chunked = bool(chunk_size(len(tape), len(ids)))
                if args.benchmark and chunked:
                    raise ValueError("Benchmark requires a single prompt chunk")
                staged = []
                cache, ids = prefill(args.root, store, net, cache, tape, ids, staged)
                write("Qwen4 › ")
                stream = Stream(enc, write)
                resident = not isinstance(cache[3], SelectedCache)
                journal = None
                if args.compact_saves and not chunked and not args.benchmark:
                    from .live_journal import MAX_TURN, Turn

                    if len(ids) <= MAX_TURN:
                        journal = Turn(net, cache, len(ids))
                with journal.observe() if journal is not None else nullcontext():
                    if args.mtp or args.edit:
                        lookup = EditLookup(enc, message) if args.edit else None
                        if args.mtp and draft is None:
                            draft = native_head(store, net)
                        before_read = store.read
                        overhead = time.monotonic() - submitted
                        row = paired(
                            net,
                            store,
                            cache,
                            enc,
                            message,
                            args.limit,
                            inputs=ids,
                            emit=stream,
                            draft=draft,
                            lookup=lookup,
                            journal=journal,
                            head="dual",
                        )
                    else:
                        before_read = store.read
                        overhead = time.monotonic() - submitted
                        row = run(
                            net,
                            store,
                            cache,
                            enc,
                            message,
                            args.limit,
                            inputs=ids,
                            resident_meter=(lambda: store.read) if resident else None,
                            emit=stream,
                        )
                stream.finish()
                if args.io:
                    turn_io = process_io()
                    print(
                        f"\nProcess I/O through reply · {turn_io.since(start_io).label()}"
                    )
                    if args.kv_slots:
                        print(
                            f"Reused KV · {(store.hot_bytes - start_hits) / 1e6:.2f} MB"
                        )
                if args.benchmark:
                    print(
                        "\n"
                        + json.dumps(
                            benchmark_result(row, len(tape), args.workers, peak_bytes())
                            | {
                                "expert_slots": args.expert_slots,
                                "store_read_bytes": store.read - before_read,
                            }
                        )
                    )
                    return
                tokens = [s["token"] for s in row["steps"]]
                tape.extend(ids + tokens[:-1])
                pending = tokens[-1]
                t = time.monotonic()
                cache, slot = checkpoint(
                    args.root,
                    store,
                    cache,
                    tape,
                    pending,
                    slot,
                    staged,
                    journal=journal,
                )
                del journal
                if args.io:
                    print(
                        f"Process I/O during save · {process_io().since(turn_io).label()}"
                    )
                speed = row["decode_visible_per_s"]
                rate = "n/a" if speed is None else f"{speed:.2f}"
                print(
                    f"\n{len(tape):,} cached · {overhead + row['first_seconds']:.2f}s first · "
                    f"{rate} tok/s · "
                    f"{time.monotonic() - t:.2f}s save · {peak_bytes() / 1e9:.2f} GB peak",
                    flush=True,
                )
    finally:
        store.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--verify",
        action="store_true",
        help="Check all saved historical blocks on open",
    )
    proposals = p.add_mutually_exclusive_group()
    proposals.add_argument(
        "--edit",
        action="store_true",
        help="Verify up to seven suggested tokens copied from the current user message",
    )
    proposals.add_argument(
        "--mtp",
        action="store_true",
        help="Experimental paired decoding from the first turn",
    )
    p.add_argument(
        "--workers",
        type=int,
        choices=range(1, 17),
        default=12,
        help="Parallel file readers",
    )
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="Run one short prompt without saving the turn",
    )
    p.add_argument(
        "--expert-slots",
        type=int,
        choices=(0, 16, 24, 32),
        default=32,
        help="Expert rows retained per layer. Zero uses only the shared scratch panel.",
    )
    p.add_argument(
        "--compact-saves",
        action="store_true",
        help="Verify and journal short turns to reduce autosave writes at the cost of replay on restart",
    )
    p.add_argument(
        "--kv-slots",
        type=int,
        choices=(0, 1024, 2048, 4096, 6144, 8192),
        default=0,
        help="Keep up to this many 8 KiB historical blocks per sparse layer during chat",
    )
    p.add_argument(
        "--io",
        action="store_true",
        help="Show macOS process I/O during the reply and during autosave separately",
    )
    p.add_argument("--prompt", action="append")
    p.add_argument("--limit", type=int, default=256)
    p.add_argument(
        "--context", type=int, default=CAP, help="Total token budget including replies"
    )
    args = p.parse_args()
    if not 1 <= args.context <= CAP:
        p.error(f"Context must be between 1 and {CAP} tokens")
    if args.benchmark and len(args.prompt or []) != 1:
        p.error("--benchmark requires one --prompt")
    if not 1 <= args.limit <= 1024:
        p.error("Use 1 to 1024 reply tokens")
    if mx.device_info()["architecture"] != "applegpu_g17g" or os.environ.get(
        "MLX_SDPA_BLOCKS", "0"
    ) not in ("0", "64"):
        p.error("This compact reader requires the tested M5 SDPA layout")
    os.umask(0o077)
    args.root.mkdir(parents=True, exist_ok=True)
    with exclusive(args.root):
        marker = args.root / ".live-v1"
        if not marker.exists():
            if any(x.name != ".build.lock" for x in args.root.iterdir()):
                p.error("Use an empty directory or a live session")
            marker.touch()
        session(args)


if __name__ == "__main__":
    main()
