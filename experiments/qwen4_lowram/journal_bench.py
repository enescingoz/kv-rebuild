"""Compare five logged turns against serial snapshots, reopening after each save."""

import argparse
import ctypes as ct
import json
import os
import tempfile
import time
from pathlib import Path

import mlx.core as mx

from footprint import peak_bytes

from . import live, verified_chat
from .decode_index import install
from .edit_lookup import EditLookup
from .history import (
    LAYERS,
    SIZES,
    check_span,
    path_for,
    read_report,
    read_tokens,
    save_json,
    sha,
)
from .journal_report import PROMPTS, TURNS, stats
from .live_journal import Turn, _stamp
from .metrics import process_io
from .paired import native_head
from .reader import History, selected_attention
from .rewind import GDN
from .rewind_report import prediction_hash
from .turns import input_hash
from .weights import REVISION


def clone(source, dest):
    """Private APFS copy on write. Never link to or open the source for writes."""
    fn = ct.CDLL(None, use_errno=True).clonefile
    fn.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int]
    fn.restype = ct.c_int
    if fn(os.fsencode(source), os.fsencode(dest), 0):
        code = ct.get_errno()
        raise OSError(code, "Need clonefile support on the same APFS volume")
    if source.samefile(dest):
        raise ValueError("The working copy must have its own inode")


def prepare(root, archive, n, store):
    if not n:
        return sha(b"")
    h = History(archive, n, io=store)
    ids = read_tokens(archive, h.report["tokens"])
    if len(ids) != n or h.report["revision"] != REVISION:
        raise ValueError("Wrong history")
    chunks = []
    end = n
    while end:
        report = read_report(archive, end)
        start = report["start"]
        if not 0 <= start < end:
            raise ValueError("Bad segment chain")
        checks = {
            f"{i}.{t}": report["layers"][i]["segments"][t]
            for i in LAYERS
            for t in ("kv", "pool")
        }
        chunks.append({"start": start, "end": end, **checks})
        end = start
    for i in LAYERS:
        for t in ("kv", "pool"):
            dest = path_for(root, i, t)
            clone(path_for(archive, i, t), dest)
            if dest.stat().st_size < n * SIZES[t]:
                raise ValueError("Incomplete source")
            os.truncate(dest, n * SIZES[t])
    state = {
        f"{i}.{j}": value
        for i, c in enumerate(h.new())
        if i in GDN
        for j, value in enumerate(c.cache)
    }
    state["ids"] = mx.array(ids, dtype=mx.int32)
    file = root / "live-0.safetensors"
    mx.save_safetensors(str(file), state)
    save_json(
        root / "live.json",
        {
            "count": n,
            "version": 2,
            "slot": 0,
            "pending": None,
            "revision": REVISION,
            "sha256": sha(file.read_bytes()),
            "spans": chunks[::-1],
        },
    )
    return sha(ids)


def fingerprint(cc):
    state = {}
    for i, c in enumerate(cc):
        tensors = c.state[:5] if i in LAYERS else c.cache
        for j, x in enumerate(tensors):
            if x is not None:
                state[f"{i}.{j}"] = x
    return _stamp(state)


def trial(path, store, net, enc, session, message, draft, mode, logging):
    cc, tape, last, slot = session
    start = len(tape)
    ids = (
        live.turn_input(enc, message, last)
        if tape
        else live.START + enc.encode_ordinary(message) + live.END
    )
    observed = Turn(net, cc, len(ids)) if logging else None

    def generate():
        if mode == "serial":
            return live.run(
                net,
                store,
                cc,
                enc,
                message,
                64,
                inputs=ids,
                resident_meter=None if start >= live.MIN_DISK else lambda: store.read,
            )
        return verified_chat.run(
            net,
            store,
            cc,
            enc,
            message,
            64,
            inputs=ids,
            emit=lambda _: None,
            draft=draft if mode == "mtp" else None,
            lookup=EditLookup(enc, message) if mode == "edit" else None,
            head="dual",
            journal=observed,
        )

    if observed:
        with observed.observe():
            result = generate()
    else:
        result = generate()
    tokens = [s["token"] for s in result["steps"]]
    tape.extend(ids + tokens[:-1])
    pending = tokens[-1]
    io = process_io()
    t = time.perf_counter()
    updated, slot = live.checkpoint(
        path, store, cc, tape, pending, slot, journal=observed
    )
    save = time.perf_counter() - t
    writes = process_io().since(io)
    state = fingerprint(updated)
    manifest = path / "live.json"
    meta = json.loads(manifest.read_bytes())
    if meta["version"] != (3 if logging else 2):
        raise ValueError("Unexpected fallback to full snapshot")
    file = path / (
        f"live-step-{len(meta['steps']) - 1}.safetensors"
        if logging
        else f"live-{slot}.safetensors"
    )
    payload = file.stat().st_size
    appended = 0
    if meta["spans"]:
        span = meta["spans"][-1]
        for i in LAYERS:
            for kind in ("kv", "pool"):
                check_span(
                    path, i, kind, span["start"], span["end"], span[f"{i}.{kind}"]
                )
                appended += (span["end"] - span["start"]) * SIZES[kind]
    before = store.read
    t = time.perf_counter()
    reopened = live.restore(path, store, net=net)
    seconds = time.perf_counter() - t
    if reopened[1:] != (tape, pending, slot) or store.read != before:
        raise ArithmeticError("Bad token tape, pending ID or an extra expert read")
    actual = fingerprint(reopened[0])
    if state != actual:
        raise ArithmeticError("Different state after reopen")
    return (
        reopened,
        {
            "mode": mode,
            "version": meta["version"],
            "state_sha256": state,
            "restored_sha256": actual,
            "ids_sha256": input_hash(tape + [pending]),
            "input_sha256": input_hash(ids),
            "prediction_sha256": prediction_hash(result["steps"]),
            "peak_bytes": peak_bytes(),
            "save_seconds": save,
            "restore_seconds": seconds,
            "payload_bytes": payload,
            "appended_bytes": appended,
            "manifest_bytes": manifest.stat().st_size,
            "read_bytes": writes.read_bytes,
            "write_bytes": writes.write_bytes,
            "logical_writes": writes.logical_writes,
            "passes": len(result.get("rounds", ())) or len(tokens) - 1,
            "rejected": sum(
                len(r["kv_bytes"]) - r["kept"] for r in result.get("rounds", ())
            ),
        },
        len(ids),
        len(tokens),
    )


def check(work, model, archive, prefix):
    enc = live.encoder(model)
    store, net = live.load_network(model, work, 16, expert_slots=0)
    try:
        paths = {k: work / k for k in ("snapshot", "compact")}
        sessions = {}
        hashes = set()
        for name, folder in paths.items():
            folder.mkdir()
            hashes.add(prepare(folder, archive, prefix, store))
            sessions[name] = live.restore(folder, store, net=net)
        if len(hashes) != 1:
            raise ValueError("Different histories")
        report = {
            "prompts_sha256": PROMPTS,
            "revision": REVISION,
            "max_context": live.CAP,
            "prefix": prefix,
            "prefix_sha256": hashes.pop(),
            "turns": [],
            "architecture": mx.device_info()["architecture"],
            "mlx": mx.__version__,
        }
        for i in LAYERS:
            install(net.model.layers[i].self_attn.indexer)
        draft = native_head(store, net)
        with selected_attention():
            for j, (method, question) in enumerate(TURNS):
                row = {"method": method, "start": len(sessions["compact"][1])}
                for key in list(paths) if j % 2 == 0 else list(paths)[::-1]:
                    logged = key == "compact"
                    session, result, count, preds = trial(
                        paths[key],
                        store,
                        net,
                        enc,
                        sessions[key],
                        question,
                        draft,
                        method if logged else "serial",
                        logged,
                    )
                    sessions[key] = session
                    row[key] = result
                    row.update(
                        input_tokens=count, predictions=preds, end=len(session[1])
                    )
                for field in (
                    "input_sha256",
                    "prediction_sha256",
                    "state_sha256",
                    "ids_sha256",
                ):
                    if row["snapshot"][field] != row["compact"][field]:
                        raise ArithmeticError(f"Turn {j + 1} changed {field}")
                report["turns"].append(row)
                print(
                    "turn",
                    j + 1,
                    "positions",
                    row["end"],
                    "predictions",
                    preds,
                    "write MB",
                    *(round(row[k]["write_bytes"] / 1e6, 3) for k in paths),
                    flush=True,
                )
        for k, folder in paths.items():
            restored = live.restore(folder, store, net=net, verify=True)
            if (
                restored[1:] != sessions[k][1:]
                or fingerprint(restored[0]) != report["turns"][-1][k]["state_sha256"]
            ):
                raise ArithmeticError("Failed end-to-end restore")
        report["verified"] = True
        return report
    finally:
        store.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path)
    p.add_argument("--prefix", choices=(0, 4096, 491520), type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if bool(args.root) != bool(args.prefix):
        p.error("Set both --root and --prefix for a populated history")
    if args.output.exists():
        p.error("Choose a new output path")
    os.umask(0o077)
    mx.set_cache_limit(256 << 20)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        result = check(Path(folder), args.model, args.root, args.prefix)
    print(stats(result))
    save_json(args.output, result)


if __name__ == "__main__":
    main()
