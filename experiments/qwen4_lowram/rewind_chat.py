"""Record, branch, or extract one Qwen4 reply. Never modify an existing session."""

import argparse
import json
import os
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx

from footprint import peak_bytes

from .corpus import END, LIMIT, START, STOP, encoder
from .history import save_json
from .query import load_network, run
from .reader import History, selected_attention
from .rewind import Recorder, Tape, load_transition
from .rewind_index import CorrectionIndex
from .rewind_report import prediction_hash
from .turns import Stream, turn_input
from .weights import Store, empty_cache


def load_reply(history, folder):
    meta = json.loads((folder / "observed.json").read_bytes())
    tape = Tape.load(history, folder / "reply.safetensors", meta["checksum"])
    if (
        tape.anchor != meta["anchor"]
        or tape.length != meta["steps"]
        or tape.prefix != meta.get("prefix", tape.prefix)
    ):
        raise ValueError("Wrong reply boundaries")
    return tape


def write_reply(tape, folder):
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    path = folder / "reply.safetensors"
    checksum = tape.save(path)
    save_json(
        folder / "observed.json",
        {
            "steps": tape.length,
            "anchor": tape.anchor,
            "prefix": tape.prefix,
            "checksum": checksum,
        },
    )
    return path.stat().st_size


def branch_inputs(tape, after, enc, prompt, replace):
    """Keep consumed IDs separate from the prediction waiting at a boundary."""
    if not 0 <= after <= tape.length:
        raise ValueError("Choose an existing recorded position")
    width = tape.anchor - tape.prefix + after
    token = tape.ids[width]
    if prompt is not None:
        ids = turn_input(enc, prompt, token)
    elif replace is not None:
        ids = enc.encode_ordinary(replace)
        if not ids:
            raise ValueError("Empty replacement")
    elif token in STOP:
        raise ValueError("Reply ended. Supply --prompt or --replace to branch.")
    else:
        ids = [token]
    return tape.ids[:width], ids


def make_index(args, scratch):
    """Leave the recording untouched. Store a disposable acceleration index."""
    start = time.perf_counter()
    prefix = SimpleNamespace(root=args.root, n=args.at) if args.root else None
    tape = load_reply(prefix, args.source)
    opened = time.perf_counter()
    st = Store(args.model, scratch)
    try:
        index = CorrectionIndex.build(tape, lambda i: load_transition(st, i))
        built = time.perf_counter()
        args.make_index.mkdir(parents=True, exist_ok=False, mode=0o700)
        path = args.make_index / "corrections.safetensors"
        checksum = index.save(path)
        info = {
            "index_sha256": checksum,
            "tape_sha256": tape.checksum,
            "steps": tape.length,
            "weight_bytes": st.read,
            "index_bytes": path.stat().st_size,
            "open_seconds": opened - start,
            "build_seconds": built - opened,
            "save_seconds": time.perf_counter() - built,
            "peak_bytes": peak_bytes(),
        }
        save_json(args.make_index / "index.json", info)
        return info
    finally:
        st.close()


def extract(args, scratch):
    """Create a zero-length tape with the chosen pending token and no future."""
    start = time.perf_counter()
    prefix = SimpleNamespace(root=args.root, n=args.at) if args.root else None
    tape = load_reply(prefix, args.source)
    index = CorrectionIndex.open(tape, args.index) if args.index else None
    opened = time.perf_counter()
    st = Store(args.model, scratch)
    try:
        cut = tape.cut(st, args.after, index=index)
        restored = time.perf_counter()
        if args.export_live:
            from .live import MIN_DISK, checkpoint

            if cut.anchor >= MIN_DISK:
                raise ValueError("Use --extract for a disk-backed prefix")

            # A new folder gets independent buffers and its own rotating slots.
            root = args.output
            root.mkdir(parents=True, exist_ok=False, mode=0o700)
            cc, pending = cut.restore(None, 0)
            checkpoint(root, None, cc, cut.ids[:-1], pending, 0)
            (root / ".live-v1").touch(mode=0o600)
            size = sum(f.stat().st_size for f in root.iterdir())
        else:
            size = write_reply(cut, args.output)
        return {
            "anchor": cut.anchor,
            "weight_bytes": st.read,
            "open_seconds": opened - start,
            "restore_seconds": restored - opened,
            "save_seconds": time.perf_counter() - restored,
            "file_bytes": size,
            "peak_bytes": peak_bytes(),
        }
    finally:
        st.close()


def answer(args, st, net):
    enc = encoder(args.model)
    history = History(args.root, args.at, io=st) if args.root else None
    start = time.perf_counter()
    if args.source:
        tape = load_reply(history, args.source)
        old, inputs = branch_inputs(tape, args.after, enc, args.prompt, args.replace)
        index = CorrectionIndex.open(tape, args.index) if args.index else None
        cc, _ = tape.restore(net, args.after, index=index)
        del index, tape
    else:
        cc = history.new() if history else [empty_cache(i) for i in range(40)]
        old = []
        inputs = (
            turn_input(enc, args.prompt)
            if history
            else START + enc.encode_ordinary(args.prompt) + END
        )
    ready = time.perf_counter()
    if cc[3].offset + len(inputs) + args.limit - 1 > (LIMIT if history else 4095):
        raise ValueError(
            "Use a prepared prefix for longer chats or shorten the prompt and reply"
        )
    if len(inputs) > 2048:
        raise ValueError("Use a prepared prefix for prompts over 2,048 framed tokens")

    def step(ids):
        return run(
            net,
            st,
            cc,
            enc,
            "",
            1,
            inputs=ids,
            resident_meter=None if history else lambda: st.read,
        )["steps"][0]

    stream = Stream(enc, lambda text: print(text, end="", flush=True))
    if args.source and args.prompt is None:
        # Include the waiting token or its replacement in the displayed reply.
        for token in inputs:
            stream(token)
    if args.replace is not None:
        for token in inputs[:-1]:
            step([token])
        first = step(inputs[-1:])
    else:
        first = step(inputs)
    predictions = [first]
    pending = first["token"]
    if pending not in STOP:
        stream(pending)
    recorder = Recorder(cc, old + inputs, pending) if args.output else None
    with recorder.observe(net) if recorder else nullcontext():
        for _ in range(args.limit - 1):
            if pending in STOP:
                break
            row = step([pending])
            predictions.append(row)
            pending = row["token"]
            if recorder:
                recorder.append(cc, pending)
            if pending not in STOP:
                stream(pending)
    stream.finish()
    print()
    elapsed = time.perf_counter() - ready
    data = {
        "predictions": len(predictions),
        "prediction_sha256": prediction_hash(predictions),
        "start": first["offset"],
        "open_and_restore_seconds": ready - start,
        "generation_seconds": elapsed,
    }
    if recorder:
        tape = recorder.finish(cc)
        data.update(steps=tape.length, file_bytes=write_reply(tape, args.output))
    return {**data, "peak_bytes": peak_bytes()}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path, help="Prepared prefix directory")
    p.add_argument("--at", type=int, help="Prepared prefix length")
    p.add_argument("--from", dest="source", type=Path, help="Saved reply directory")
    p.add_argument("--after", type=int, help="Number of generated IDs already consumed")
    action = p.add_mutually_exclusive_group()
    p.add_argument("--index", type=Path, help="Optional correction index for --from")
    action.add_argument(
        "--make-index", type=Path, help="Build a new correction index for --from"
    )
    action.add_argument("--prompt", help="Ask a new question")
    action.add_argument("--replace", help="Replace the pending ID with this text")
    action.add_argument(
        "--extract", action="store_true", help="Export just this restart point"
    )
    action.add_argument(
        "--export-live",
        action="store_true",
        help="Open a fresh-history cut in the live terminal",
    )
    p.add_argument("--output", type=Path, help="New private directory for the reply")
    p.add_argument("--limit", type=int, default=128)
    args = p.parse_args(argv)
    if bool(args.root) != (args.at is not None) or (
        args.at is not None and (not 4096 <= args.at <= 1000000 or args.at % 4)
    ):
        p.error("Use --root and --at together for an aligned prepared prefix")
    if not 1 <= args.limit <= 1024:
        p.error("Use a reply limit between 1 and 1024")
    if args.make_index:
        if not args.source or args.index or args.after is not None or args.output:
            p.error("Use --make-index with --from and no output, index or cut")
        if args.make_index.exists() or args.make_index.is_symlink():
            p.error("Choose a new index directory")
        return args
    if args.index and not args.source:
        p.error("--index requires --from")
    if bool(args.source) != (args.after is not None) or (
        args.after is not None and args.after < 0
    ):
        p.error("Use --from and a nonnegative --after together")
    if not args.source and not (args.prompt or "").strip():
        p.error("Supply --prompt for the first reply")
    if args.export_live and args.root:
        p.error("Prepared prefixes must use --extract to share their saved KV")
    if (args.extract or args.export_live or not args.source) and not args.output:
        p.error("Supply a new --output directory")
    if args.output and (args.output.exists() or args.output.is_symlink()):
        p.error("Refusing to replace an existing output")
    return args


def main():
    args = parse()
    os.umask(0o077)
    exporting = args.extract or args.export_live or args.make_index
    mx.set_cache_limit((64 if exporting else 256) << 20)
    with tempfile.TemporaryDirectory() as tmp:
        if args.make_index:
            result = make_index(args, tmp)
        elif exporting:
            result = extract(args, tmp)
        else:
            st, net = load_network(args.model, tmp, 16, expert_slots=32)
            try:
                with selected_attention():
                    result = answer(args, st, net)
            finally:
                st.close()
        print(json.dumps(result))


if __name__ == "__main__":
    main()
