"""Change an interior fact without repacking unrelated pages. Test local state and answers."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from check_seek import SEED, N, different, step
from compare_replay import replay
from cone import ENTRY, HEADER, MAGIC, PAGE, VOCAB, Tape, carry, seek
from dense_reference import digest
from direct_seek import continuation
from experiment import encode
from native import DEFAULT_MODEL, LAYERS, State, load_model
from pages import STEP
from readback import ask, grade, make_tape, questions


def replace(tape, at, old, new):
    """Return a new QBC1 snapshot. Offsets are token IDs, with a checked old value."""
    for seq in (old, new):
        ids = np.asarray(seq)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or not ids.size
            or ids.min() < 0
            or ids.max() >= VOCAB
        ):
            raise ValueError("Invalid replacement IDs")
    if (
        type(at) is not int
        or len(old) != len(new)
        or not 0 <= at <= tape.size - len(old)
    ):
        raise ValueError("Expected a fixed-width in-bounds replacement")
    end = at + len(new)
    start_page = at // PAGE
    stop_page = (end - 1) // PAGE + 1
    base = start_page * PAGE
    updated = tape.read(base, min(tape.size, stop_page * PAGE))
    if not np.array_equal(updated[at - base : end - base], old):
        raise ValueError("Stale edit")
    updated[at - base : end - base] = new
    changed = Tape.build([updated])
    count = (tape.size + PAGE - 1) // PAGE
    header = bytearray(HEADER.pack(MAGIC, tape.size, count))
    offset = HEADER.size + ENTRY.size * count
    payloads = []
    for i in range(count):
        source, j = (
            (changed, i - start_page) if start_page <= i < stop_page else (tape, i)
        )
        pos, size, crc = source._entry(j)
        header.extend(ENTRY.pack(offset, size, crc))
        payloads.append(memoryview(source.data)[pos : pos + size])
        offset += size
    return Tape(b"".join([header, *payloads]))


def model_check(model, tok, before, after, independent, key, old, new, block):
    # Reference at 32K starts at zero. The 4M reference computes all layers
    # on the local dependency window, never an ordinary full-attention prefix.
    replies = []
    for tape, value in ((before, old), (after, new), (before, old)):
        row = ask(model, tok, tape, key, "access code")
        grade(row, value)
        replies.append({k: row[k] for k in ("correct", "offset", "total_seconds")})
    start = perf_counter()
    candidate = seek(model, after, block)
    seek_s = perf_counter() - start
    start = perf_counter()
    if independent.size == 32768:
        state = State()
        for ids in independent.read(0, (block + 1) * STEP).reshape(-1, STEP):
            expected = step(model, state, ids)
            state = carry(expected[1])
        control = "sequential_local"
    else:
        expected = replay(model, independent, block)
        control = "all_layers_local_window"
    ref_s = perf_counter() - start
    errors = different(candidate, expected)
    stale = different(candidate, seek(model, before, block))
    a, x = continuation(model, candidate, 4)
    b, y = continuation(model, expected, 4)
    if (
        any(errors)
        or not any(stale)
        or not np.array_equal(a, b)
        or not np.array_equal(x, y)
    ):
        raise ValueError("Wrong state, unchanged state or continuation mismatch")
    return {
        "answers_before_after_undo": replies,
        "block": block,
        "reference": control,
        "seek_s": seek_s,
        "reference_s": ref_s,
        "kv_hidden_differences": sum(errors),
        "changed_from_original": sum(stale),
        "greedy_matched": len(a),
        "logits_matched": int(x.size),
    }


def run(a):
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    model = None
    outputs = []
    for n in (32768, N):
        tape = make_tape(tok, n)
        base = sha256(tape.data).hexdigest()
        if n == N and base != json.loads(a.control.read_bytes())["checksum"]:
            raise ValueError("Different 4M job history")
        ids = tape.read(0, n)
        selected = {n // 4096, n // 2048, 3 * n // 4096}
        cases = []
        for i, (at, record, key, kind, old) in enumerate(questions(tok, SEED, n)):
            if i not in selected:
                continue
            if kind != "access code":
                raise ValueError("Expected an ID question")
            new = str(1099999 - int(old))
            old_ids = encode(tok, old)
            new_ids = encode(tok, new)
            offset = (
                next(
                    j
                    for j in range(len(record))
                    if record[j : j + len(old_ids)] == old_ids
                )
                + at
            )
            block = (offset + len(old_ids) - 1) // STEP
            if block <= LAYERS or old == new:
                raise ValueError("Uninformative edit")
            start = perf_counter()
            changed = replace(tape, offset, old_ids, new_ids)
            seconds = perf_counter() - start
            ref = ids.copy()
            ref[offset : offset + len(old_ids)] = new_ids
            start = perf_counter()
            fresh = Tape.build([ref])
            full_s = perf_counter() - start
            if (
                changed.data != fresh.data
                or not np.array_equal(changed.read(0, n), ref)
                or sha256(tape.data).hexdigest() != base
            ):
                raise ValueError("Snapshot differs from a complete rebuild")
            item = {
                "offset": offset,
                "width": len(new_ids),
                "pages_repacked": (offset + len(new_ids) - 1) // PAGE
                - offset // PAGE
                + 1,
                "verified_ids": n,
                "archive_bytes": len(changed.data),
                "updated_sha256": sha256(changed.data).hexdigest(),
                "edit_s": seconds,
                "repack_s": full_s,
            }
            if a.inference:
                if model is None:
                    import mlx.core as mx

                    mx.set_cache_limit(32 << 20)
                    model, _ = load_model(a.model)
                item["local"] = model_check(
                    model, tok, tape, changed, fresh, key, old, new, block
                )
            cases.append(item)
            print(n, i, round(seconds, 4), round(full_s, 4), flush=True)
        if len(cases) != 3:
            raise ValueError("Incomplete cases")
        outputs.append(
            {
                "tokens": n,
                "original_sha256": base,
                "archive_bytes": len(tape.data),
                "cases": cases,
            }
        )
    return {
        "inputs": {
            "code": digest(Path(__file__)),
            "control": digest(a.control),
            "tokenizer": digest(a.model / "tokenizer.json"),
            "model": digest(a.model / "model.safetensors") if a.inference else None,
        },
        "histories": outputs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--control", type=Path, default=Path("runs/readback.json"))
    p.add_argument("--inference", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new report path")
    report = run(a)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
