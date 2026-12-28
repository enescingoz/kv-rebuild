"""Force every possible draft cut and check the live cache after each commit.

These proposals deliberately use saved answers and injected errors. This is a
causality and state parity check only. Never time it as generation.
"""

import argparse
import json
import tempfile
from pathlib import Path

import mlx.core as mx

from footprint import peak_bytes

from .block_report import audit, layout
from .corpus import STOP
from .decode_index import install
from .history import LAYERS, save_json, sha
from .paired import commit, evaluate_block
from .query import load_network
from .reader import History, selected_attention
from .rewind import Tape
from .rewind_probe import check_prefix, compare, state_hashes
from .rewind_report import REFERENCES, ROOT, prediction_hash
from .weights import digest


def verify(net, history, ref, folder):
    check_prefix(history, ref)
    obs = json.loads((folder / "observed.json").read_bytes())
    tape = Tape.load(history, folder / "reply.safetensors", obs["checksum"])
    steps = ref["results"][obs["turn"]]["steps"]
    if len(steps) != tape.length + 1 or tape.anchor != steps[0]["offset"]:
        raise ValueError("Recording and full-cache reference disagree")
    cc, pending = tape.restore(net, 0)
    if state_hashes(cc) != obs["states"][0] or pending != steps[0]["token"]:
        raise ValueError("Wrong initial cache or pending input")
    rows = []
    passes = []
    for width, expected in layout(tape.length):
        j = len(rows)
        start = cc[3].offset
        old = sum(cc[i].union_bytes for i in LAYERS)
        proposals = [s["token"] for s in steps[j + 1 : j + width]]
        if expected < width:
            proposals[expected - 1] = (proposals[expected - 1] + 1) % 240000
        scores, hidden, traffic = evaluate_block(net, cc, pending, proposals)
        tokens = mx.argmax(scores, axis=-1).tolist()[0]
        keep = next(
            (
                b + 1
                for b, p in enumerate(proposals)
                if tokens[b] != p or tokens[b] in STOP
            ),
            width,
        )
        if keep != expected:
            raise ArithmeticError(
                f"Unexpected draft cut {keep} at {start}, expected {expected}"
            )
        commit(cc, start, keep, width=width)
        accepted = [
            {
                "token": t,
                "offset": start + b + 1,
                "stop": t in STOP,
                "hidden_sha256": digest(hidden[:, b : b + 1]),
                "logits_sha256": digest(scores[:, b : b + 1]),
            }
            for b, t in enumerate(tokens[:keep])
        ]
        compare(accepted, steps[j + 1 : j + 1 + keep])
        if state_hashes(cc) != obs["states"][j + keep]:
            raise ArithmeticError(f"Wrong state after {start} plus {keep} of {width}")
        union = sum(cc[i].union_bytes for i in LAYERS) - old
        passes.append([width, keep, traffic, union])
        rows.extend(accepted)
        pending = tokens[keep - 1]
        if len(passes) % 20 == 0:
            print(folder.name, len(rows), flush=True)
    return {
        "anchor": tape.anchor,
        "predictions": len(rows),
        "prediction_sha256": prediction_hash(rows),
        "turn": obs["turn"],
        "state_hashes_sha256": sha(json.dumps(obs["states"]).encode()),
        "peak_bytes": peak_bytes(),
        "passes": passes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output file")
    mx.set_cache_limit(256 << 20)
    reports = {}
    with tempfile.TemporaryDirectory() as tmp:
        st, net = load_network(args.model, tmp, 16, expert_slots=32)
        try:
            history = History(args.root, 524288, io=st)
            for i in LAYERS:
                install(net.model.layers[i].self_attn.indexer)
            with selected_attention():
                for name, file in REFERENCES.items():
                    ref = json.loads((ROOT / file).read_bytes())
                    reports[name] = verify(net, history, ref, args.work / name)
                    print(
                        name,
                        reports[name]["predictions"],
                        reports[name]["peak_bytes"],
                        flush=True,
                    )
            print(audit(reports), flush=True)
            save_json(args.output, reports)
        finally:
            st.close()


if __name__ == "__main__":
    main()
