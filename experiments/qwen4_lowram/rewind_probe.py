"""Check saved replies across a process restart, including interior positions."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import mlx.core as mx

from footprint import peak_bytes

from .corpus import encoder
from .history import LAYERS, read_tokens, save_json, sha
from .query import load_network, run
from .reader import History, selected_attention
from .rewind import GDN, Recorder, Tape, _project, checkpoint_id
from .rewind_index import CorrectionIndex, predict
from .rewind_report import REFERENCES, ROOT, audit, prediction_hash
from .turns import input_hash, turn_input
from .weights import REVISION, digest


def check_prefix(history, ref):
    # Timing metadata changes on every fresh build. The sidecar remains
    # bound to its own local build, but these checks compare content.
    r = history.report
    ids = read_tokens(history.root, r["tokens"])
    if (
        ref["revision"] != REVISION
        or r["revision"] != REVISION
        or r["model"] != ref["model"]
        or len(ids) != ref["prefix"]
        or sha(ids) != ref["prefix_sha256"]
        or {str(i): digest(history.pool[i]) for i in LAYERS} != ref["pooled_sha256"]
    ):
        raise ValueError("Different prefix content, model or index")


def state_hashes(cache):
    """Hash the 62 recurrent/conv tensors and all 40 sparse suffix tensors."""
    signatures = [digest(x) for i in GDN for x in cache[i].cache]
    for i in LAYERS:
        c = cache[i]
        suffix = c.index_block_keys[:, :, c.base // 4 :]
        signatures.extend(digest(x) for x in (c.keys, c.values, c.index_keys, suffix))
    return signatures


def compare(steps, reference):
    if len(steps) != len(reference):
        raise ArithmeticError("Wrong number of predictions")
    for step, expected in zip(steps, reference, strict=True):
        for key in ("token", "offset", "stop", "hidden_sha256", "logits_sha256"):
            if step[key] != expected[key]:
                raise ArithmeticError(f"{key} differs at {expected['offset']}")


def record(net, st, history, enc, ref, folder):
    cc = history.new()
    suffix, pending = [], None
    turns = ref["results"]
    longest = max(range(len(turns)), key=lambda j: len(turns[j]["steps"]))
    for j, turn in enumerate(turns[: longest + 1]):
        ids = turn_input(enc, turn["prompt"], pending)
        if cc[3].offset != turn["start"] or input_hash(ids) != turn["input_sha256"]:
            raise ArithmeticError("Input differs from saved reference")
        count = 1 if j == longest else len(turn["steps"])
        row = run(net, st, cc, enc, turn["prompt"], count, inputs=ids)
        compare(row["steps"], turn["steps"][:count])
        pending = row["steps"][-1]["token"]
        suffix.extend(ids + [s["token"] for s in row["steps"][:-1]])
    recorder = Recorder(cc, suffix, pending)
    signatures = [state_hashes(cc)]
    with recorder.observe(net):
        for j, expected in enumerate(turns[longest]["steps"][1:], start=1):
            step = run(net, st, cc, enc, "", 1, inputs=[pending])["steps"][0]
            compare([step], [expected])
            pending = step["token"]
            recorder.append(cc, pending)
            signatures.append(state_hashes(cc))
            if j % 32 == 0:
                print(f"Recorded {j} positions", flush=True)
    then = time.perf_counter()
    tape = recorder.finish(cc)
    path = folder / "reply.safetensors"
    checksum = tape.save(path)
    seconds = time.perf_counter() - then
    evidence = {
        "turn": longest,
        "steps": tape.length,
        "anchor": tape.anchor,
        "checksum": checksum,
        "file_bytes": path.stat().st_size,
        "save_seconds": seconds,
        "peak_bytes": peak_bytes(),
        "states": signatures,
    }
    save_json(folder / "observed.json", evidence)
    print(json.dumps({k: v for k, v in evidence.items() if k != "states"}), flush=True)


def verify(net, st, history, enc, ref, folder, args):
    obs = json.loads((folder / "observed.json").read_bytes())
    before = time.perf_counter()
    tape = Tape.load(history, folder / "reply.safetensors", obs["checksum"])
    seconds = time.perf_counter() - before
    n = tape.length
    steps = ref["results"][obs["turn"]]["steps"]
    if (
        len(steps) != n + 1
        or tape.anchor != steps[0]["offset"]
        or obs["anchor"] != tape.anchor
        or obs["steps"] != n
        or len(obs["states"]) != n + 1
        or tape.ids[-n - 1 :] != [s["token"] for s in steps]
    ):
        raise ValueError("Tape and reference disagree")
    counts = {
        k: sum(x.nbytes for name, x in tape.tensors.items() if name.split(".")[0] == k)
        for k in ("anchor", "x", "ple", "ids", "k", "v", "index", "pool")
    }

    index = None
    extra = {}
    if args.index:
        info = json.loads((args.index / "index.json").read_bytes())
        before = time.perf_counter()
        index = CorrectionIndex.open(tape, args.index)
        extra = {
            "build": info,
            "open_seconds": time.perf_counter() - before,
            "codes_bytes": sum(c.nbytes for c, _, _ in index.rows.values()),
            "literals_bytes": sum(r.nbytes for _, _, r in index.rows.values()),
            "in_memory_offsets_bytes": sum(e.nbytes for _, e, _ in index.rows.values()),
        }

    def rebuild(j, use=index):
        reads = st.read
        before = time.perf_counter()
        cc, pending = tape.restore(net, j, index=use)
        dt = time.perf_counter() - before
        if st.read != reads or any(cc[i].calls != 0 for i in LAYERS):
            raise ArithmeticError("Restore ran an expert or historical selection")
        if pending != steps[j]["token"] or any(
            cc[i].offset != steps[j]["offset"] for i in LAYERS
        ):
            raise ArithmeticError("Wrong position or pending token")
        return cc, pending, dt

    timings = []
    answers = []
    predictions = []
    for j in range(n + 1):
        cc, pending, dt = rebuild(j)
        current = state_hashes(cc)
        if len(current) != 102 or current != obs["states"][j]:
            bad = [
                i
                for i, (a, b) in enumerate(zip(current, obs["states"][j], strict=True))
                if a != b
            ]
            raise ArithmeticError(f"State mismatch at {j}, tensors {bad}")
        timings.append(dt)
        if j < n:
            count = min(n - j, 8 if j in (0, n // 2, n - 8) else 1)
            answer = run(net, st, cc, enc, "", count, inputs=[pending])
            compare(answer["steps"], steps[j + 1 : j + 1 + count])
            predictions.extend(answer["steps"])
            answers.append(count)
        if j % 32 == 0:
            print("Verified through", j, flush=True)
        del cc
    # Compare the same endpoint with the usual batched projections.
    wrong, _ = tape.restore(net, n, project=lambda layer, x: layer(x))
    control = state_hashes(wrong)
    bad = sum(a != b for a, b in zip(control[:62], obs["states"][-1][:62], strict=True))
    if not bad:
        raise ArithmeticError("Numerical control did not discriminate")
    del wrong
    if index:

        def uncorrected(layer, x):
            if layer.weight.shape[0] == 8192:
                return predict(layer, x).view(mx.bfloat16)
            return _project(layer, x)

        wrong, _ = tape.restore(net, n, project=uncorrected)
        control = state_hashes(wrong)
        count = sum(
            a != b for a, b in zip(control[:62], obs["states"][-1][:62], strict=True)
        )
        if not count:
            raise ArithmeticError("Uncorrected predictor did not change state")
        del wrong
        extra["uncorrected_changed_tensors"] = count
        # Give each path a warmup, then alternate which goes first. Verify
        # all outputs outside each measured interval.
        pair = {"inputs": [], "corrected": []}
        modes = [("inputs", None), ("corrected", index)]
        for j in range(7):
            for label, use in modes:
                cc, _, dt = rebuild(n, use)
                if state_hashes(cc) != obs["states"][-1]:
                    raise ArithmeticError("Timed restore differs")
                if j:
                    pair[label].append(dt)
                del cc
            modes.reverse()
        extra["paired_seconds"] = pair
    costs = {}
    for cut in sorted({32, 64, min(128, n), n}):
        costs[str(cut)] = [rebuild(cut)[2] for _ in range(3)]
    # Ordinary one-token target replay from the identical post-prompt anchor.
    cc, pending, _ = rebuild(0)
    reads = st.read
    result = run(net, st, cc, enc, "", n, inputs=[pending])
    compare(result["steps"], steps[1:])
    if state_hashes(cc) != obs["states"][-1]:
        raise ArithmeticError("Uninterrupted replay disagrees with the endpoint")
    baseline = {
        "seconds": result["seconds"],
        "expert_file_bytes": st.read - reads,
        "kv_file_bytes": sum(cc[i].bytes for i in LAYERS),
        "steps": n,
    }
    # Branch at an interior cut with a different next input. The tape holds
    # none of this alternative continuation. Recreate it from the anchor too.
    branch_cut = n // 2
    cc, pending, _ = rebuild(0)
    replay = run(net, st, cc, enc, "", branch_cut, inputs=[pending])
    compare(replay["steps"], steps[1 : branch_cut + 1])
    alt = next(
        enc.encode_ordinary(word)[0]
        for word in (" Blue", " Green")
        if enc.encode_ordinary(word)[0] != steps[branch_cut]["token"]
    )
    expected = run(net, st, cc, enc, "", 8, inputs=[alt])
    branch_state = state_hashes(cc)
    cc, _, _ = rebuild(branch_cut)
    got = run(net, st, cc, enc, "", 8, inputs=[alt])
    compare(got["steps"], expected["steps"])
    if (
        state_hashes(cc) != branch_state
        or got["steps"][0]["logits_sha256"] == steps[branch_cut + 1]["logits_sha256"]
    ):
        raise ArithmeticError(
            "Alternative branch did not match the independent replay or change the logits"
        )
    report = {
        "model": ref["model"],
        "revision": REVISION,
        "mlx": mx.__version__,
        "architecture": mx.device_info()["architecture"],
        "case": args.case,
        "prefix": history.n,
        "checkpoint_sha256": checkpoint_id(history),
        "prefix_sha256": history.report["tokens"]["sha256"],
        "reference_sha256": sha((ROOT / REFERENCES[args.case]).read_bytes()),
        "turn": obs["turn"],
        "anchor": tape.anchor,
        "steps": n,
        "tape_bytes": obs["file_bytes"],
        "tape_sha256": obs["checksum"],
        "payload_bytes": counts,
        "save_seconds": obs["save_seconds"],
        "open_seconds": seconds,
        "record_peak_bytes": obs["peak_bytes"],
        "verify_peak_bytes": peak_bytes(),
        "state_hashes_sha256": sha(json.dumps(obs["states"]).encode()),
        "state_tensors_matched": 102 * len(timings),
        "restore_seconds_by_cut": timings,
        "predictions_matched_by_cut": answers,
        "checked_predictions_sha256": prediction_hash(predictions),
        "alternate_branch": {
            "cut": branch_cut,
            "input": alt,
            "count": len(got["steps"]),
            "saved_replay_sha256": prediction_hash(expected["steps"]),
            "restored_sha256": prediction_hash(got["steps"]),
            "changed_logits": True,
            "tensors_matched": len(branch_state),
        },
        "endpoint_seconds": costs,
        "baseline": baseline,
        "ordinary_batch_changed_recurrent_tensors": bad,
    }
    if index:
        report["correction_index"] = extra
    audit(report)
    save_json(args.output, report)
    print(
        "Passed", len(timings), "cuts,", sum(answers), "prediction checks.", flush=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["record", "verify"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--case", choices=REFERENCES, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--index", type=Path, help="Verify a saved correction index")
    args = p.parse_args()
    if args.index and args.action != "verify":
        p.error("--index is only valid with verify")
    os.umask(0o077)
    folder = args.work / args.case
    if args.action == "record":
        folder.mkdir(parents=True, exist_ok=False)
    elif not args.output or args.output.exists():
        p.error("Choose a new output file for verification")
    ref = json.loads((ROOT / REFERENCES[args.case]).read_bytes())
    mx.set_cache_limit(256 << 20)
    enc = encoder(args.model)
    with tempfile.TemporaryDirectory() as tmp:
        st, net = load_network(args.model, tmp, 16, expert_slots=32)
        try:
            history = History(args.root, ref["prefix"], io=st)
            check_prefix(history, ref)
            with selected_attention():
                if args.action == "record":
                    record(net, st, history, enc, ref, folder)
                else:
                    verify(net, st, history, enc, ref, folder, args)
        finally:
            st.close()


if __name__ == "__main__":
    main()
