"""Stream Qwen4 replies after a stored text prefix and carry KV across turns."""

import argparse
import os
import resource
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import mlx.core as mx

from footprint import peak_bytes

from .corpus import LIMIT, encoder
from .document import completed, decode_document
from .history import LAYERS, read_tokens, report_path, save_json, sha
from .metrics import DeviceSamples, disk_read_bytes
from .query import add_reader_options, reader, run
from .reader import selected_attention
from .turns import Stream, input_hash, turn_input
from .weights import MODEL, REVISION


def write(text):
    # The model should never send terminal escape sequences.
    print(
        "".join(c for c in text if c.isprintable() or c in "\n\t"), end="", flush=True
    )


def questions(prompts):
    if prompts:
        yield from prompts
        return
    while True:
        try:
            message = input("\nYou › ")
        except KeyboardInterrupt:
            print()
            return
        except EOFError:
            return
        if message.strip() in ("/quit", "/exit"):
            return
        if message.strip():
            yield message


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--at", type=int, help="Benchmark length, default 524288. Omit for a saved file"
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--limit",
        type=int,
        default=256,
        help="Prediction limit per reply including stops",
    )
    p.add_argument(
        "--prompt",
        action="append",
        help="Repeat for scripted turns, omit for live chat",
    )
    p.add_argument(
        "--output",
        type=Path,
        help="Opt in to saving the entire plaintext transcript and step digests",
    )
    p.add_argument(
        "--measure",
        action="store_true",
        help="Record device-wide GPU activity and process disk traffic in the transcript",
    )
    p.add_argument(
        "--scratch-mib",
        type=int,
        default=16,
        help="MLX allocation cache in MiB. Counts toward process footprint",
    )
    p.add_argument(
        "--mtp",
        action="store_true",
        help="Experimental paired verification. Output can differ from ordinary decoding",
    )
    p.add_argument(
        "--mtp-head",
        choices=("split", "dual", "audit"),
        default="split",
        help="Original per-row head, shared six-bit read, or both for exact comparison",
    )
    p.add_argument(
        "--warm-prompts",
        action="store_true",
        help="Reuse original cached expert rows even when a prompt exceeds the slot count",
    )
    add_reader_options(p)
    p.set_defaults(index=None)
    args = p.parse_args()
    os.umask(0o077)
    if args.index is None:
        args.index = "fused" if args.mtp else "native"
    if args.mtp and (args.index != "fused" or not args.workers):
        p.error("--mtp needs the fused index and parallel reader")
    if args.mtp_head != "split" and not args.mtp:
        p.error("--mtp-head requires --mtp")
    if args.warm_prompts and not (args.expert_slots and args.workers):
        p.error("--warm-prompts requires --expert-slots and --workers")
    if not 0 <= args.scratch_mib <= 2048:
        p.error("Use 0 to 2048 MiB for scratch")
    if args.limit < 1:
        p.error("Use a positive token limit")
    if args.measure and not args.output:
        p.error("--measure requires --output")
    if args.output and args.output.exists():
        p.error("Choose a new transcript file")
    tic = time.perf_counter()
    mx.set_cache_limit(args.scratch_mib << 20)
    enc = encoder(args.model)
    record = completed(args.root, at=args.at)
    if record is not None:
        decode_document(enc, read_tokens(args.root, record), record["document"])
        args.at = record["count"]
    elif args.at is None:
        args.at = 524288
    store, network, source = reader(
        args.model,
        args.root,
        args.at,
        args.workers,
        index=args.index,
        expert_slots=args.expert_slots,
    )
    try:
        if args.warm_prompts:
            store.warm_prompts = True
        generate = run
        extra = {}
        if args.mtp:
            from .paired import native_head
            from .verified_chat import run as verified

            print(
                "Experimental MTP. Equivalence is tested on a limited set of conversations.",
                file=sys.stderr,
            )
            generate = verified
            extra["draft"] = native_head(store, network)
            extra["head"] = args.mtp_head
        cache = source.new()
        previous = None
        report = {
            "session": True,
            "prefix": args.at,
            "model": MODEL,
            "revision": REVISION,
            "prefix_sha256": source.report["tokens"]["sha256"],
            "checkpoint_sha256": sha(report_path(args.root, args.at).read_bytes()),
            "workers": args.workers,
            "index": args.index,
            "mtp": args.mtp,
            "joint_kv": args.mtp,
            "mtp_head": args.mtp_head,
            "expert_slots": args.expert_slots,
            "warm_prompts": args.warm_prompts,
            "scratch_mib": args.scratch_mib,
            "limit": args.limit,
            "architecture": mx.device_info()["architecture"],
            "setup_seconds": time.perf_counter() - tic,
            "results": [],
        }
        print(
            f"Qwen4 · {source.n:,} saved positions · {report['setup_seconds']:.2f} s setup · /quit to exit",
            file=sys.stderr,
            flush=True,
        )
        with selected_attention():
            for message in questions(args.prompt):
                submitted = time.perf_counter()
                ids = turn_input(enc, message, previous)
                start = cache[3].offset
                if start + len(ids) + args.limit - 1 > LIMIT:
                    if args.prompt:
                        p.error("Message and reply limit exceed remaining context")
                    print(
                        "Message and reply limit exceed remaining context. Try a shorter message.",
                        file=sys.stderr,
                    )
                    continue
                if args.prompt:
                    write(f"\nYou › {message}\n")
                write("Qwen4 › ")
                stream = Stream(enc, write)
                before = disk_read_bytes() if args.measure else None
                with DeviceSamples() if args.measure else nullcontext() as gpu:
                    before_forward = time.perf_counter() - submitted
                    row = generate(
                        network,
                        store,
                        cache,
                        enc,
                        message,
                        args.limit,
                        inputs=ids,
                        emit=stream,
                        **extra,
                    )
                    stream.finish()
                    row["submit_to_first_s"] = before_forward + row["first_seconds"]
                    row["submit_to_finish_s"] = time.perf_counter() - submitted
                if gpu is not None:
                    row.update(
                        disk_read_bytes=disk_read_bytes() - before,
                        device_busy_percent=gpu.busy,
                        device_interval_seconds=gpu.interval,
                        unavailable_samples=gpu.failed,
                    )
                write("\n")
                row.update(
                    start=start, input_count=len(ids), input_sha256=input_hash(ids)
                )
                final = row["steps"][-1]
                previous = final["token"]
                if any(cache[i].offset != final["offset"] for i in LAYERS):
                    raise RuntimeError("Session lost an attention layer")
                report.update(
                    peak_process_bytes=peak_bytes(),
                    peak_resident_bytes=resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss,
                    peak_mlx_bytes=mx.get_peak_memory(),
                )
                rate = row["decode_visible_per_s"]
                speed = (
                    f"{rate:.2f} tok/s" if rate is not None else "single or empty reply"
                )
                reason = "stop" if final["stop"] else "limit"
                print(
                    f"{final['offset']:,} positions · {row['visible_tokens']} output tokens ({reason}) · "
                    f"{row['submit_to_first_s']:.2f} s first · {speed} · "
                    f"{report['peak_process_bytes'] / 1e9:.2f} GB peak",
                    file=sys.stderr,
                    flush=True,
                )
                if args.output:
                    report["results"].append(row)
                    save_json(args.output, report)
    finally:
        store.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nChat ended.", file=sys.stderr)
