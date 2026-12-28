"""Run local catch-up controls on a recorded reply with known input tokens."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import mlx.core as mx

from footprint import peak_bytes

from .history import LAYERS, save_json, sha
from .query import load_network
from .reader import History, selected_attention
from .rewind import Tape
from .rewind_probe import check_prefix, state_hashes
from .rewind_report import REFERENCES, ROOT
from .weights import digest


def forced(net, store, tape, reference, observed, stride):
    cc, _ = tape.restore(net, 0)
    tokens = tape.ids[-tape.length - 1 : -1]
    if tokens != [step["token"] for step in reference[:-1]]:
        raise ValueError("Unexpected continuation")
    checkpoints = {}
    reads = store.read
    started = time.perf_counter()
    for i in range(0, tape.length, stride):
        seq = tokens[i : i + stride]
        pos = cc[3].offset
        output = net(
            mx.array(seq, dtype=mx.int32)[None],
            cache=cc,
            position_ids=mx.arange(pos, pos + len(seq), dtype=mx.int32)[None],
            return_hidden=True,
            skip_logits=True,
        )
        if output.logits is not None:
            raise RuntimeError("Head unexpectedly ran")
        hidden = output.hidden_states[0][:, -1:]
        mx.eval(hidden)
        if i + len(seq) in {32, 64, 128, tape.length}:
            checkpoints[str(i + len(seq))] = time.perf_counter() - started
    mx.eval([c.state for c in cc])
    elapsed = time.perf_counter() - started
    hashes = state_hashes(cc)
    changed = [
        j
        for j, (a, b) in enumerate(zip(hashes, observed["states"][-1], strict=True))
        if a != b
    ]
    hidden_digest = digest(hidden)
    if stride == 1 and (changed or hidden_digest != reference[-1]["hidden_sha256"]):
        raise ArithmeticError(f"Native replay diverged at tensors {changed}")
    if any(cc[i].offset != tape.anchor + tape.length for i in LAYERS):
        raise ArithmeticError("Incomplete replay")
    return {
        "chunk": stride,
        "seconds": elapsed,
        "checkpoints": checkpoints,
        "hidden_sha256": hidden_digest,
        "changed_tensors": changed,
        "expert_file_bytes": store.read - reads,
        "kv_file_bytes": sum(cc[i].bytes for i in LAYERS),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--case", choices=REFERENCES, required=True)
    args = p.parse_args()
    os.umask(0o077)
    if args.output.exists():
        p.error("Choose a new report path")
    folder = args.work / args.case
    observed = json.loads((folder / "observed.json").read_bytes())
    ref = json.loads((ROOT / REFERENCES[args.case]).read_bytes())
    reference = ref["results"][observed["turn"]]["steps"]
    mx.set_cache_limit(256 << 20)
    with tempfile.TemporaryDirectory() as tmp:
        store, net = load_network(args.model, tmp, 16, expert_slots=32)
        try:
            history = History(args.root, ref["prefix"], io=store)
            tape = Tape.load(
                history, folder / "reply.safetensors", observed["checksum"]
            )
            check_prefix(history, ref)
            if len(reference) != tape.length + 1:
                raise ValueError("Wrong checkpoint or reply")
            report = {
                "case": args.case,
                "tape_sha256": observed["checksum"],
                "state_hashes_sha256": sha(json.dumps(observed["states"]).encode()),
                "steps": tape.length,
            }
            with selected_attention():
                for stride in (1, 32):
                    result = forced(net, store, tape, reference, observed, stride)
                    print(
                        args.case,
                        stride,
                        result["seconds"],
                        len(result["changed_tensors"]),
                        flush=True,
                    )
                    report[f"known_{stride}"] = result
            report["process_peak_bytes"] = peak_bytes()
            save_json(args.output, report)
        finally:
            store.close()


if __name__ == "__main__":
    main()
