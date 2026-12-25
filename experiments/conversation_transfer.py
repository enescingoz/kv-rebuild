"""Test the frozen cited reader on a separate set of two-person conversations."""

import argparse
import json
import os
from collections import Counter
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from unicodedata import normalize

import numpy as np
from tokenizers import Tokenizer

from check_seek import N, save_progress
from compact_qa import answer
from cone import Tape
from dense_reference import digest, prepare
from experiment import encode
from memory_qa import evaluate
from native import DEFAULT_MODEL
from quoted_reports import PIN
from time_check import fingerprint
from time_scope import rank

DATA = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
SEED = "kv-rebuild/locomo/v1"


def sample(items):
    """Two questions per conversation and available category, by index hash."""
    rows = []
    for i, item in enumerate(items):
        for category in range(1, 6):
            group = [j for j, r in enumerate(item["qa"]) if r["category"] == category]
            chosen = sorted(group, key=lambda j: fingerprint([SEED, i, j]))[:2]
            rows.extend((i, j) for j in chosen)
    return sorted(rows, key=lambda p: fingerprint([SEED, "order", *p]))


def encode_session(tok, conversation, n):
    name = f"session_{n}"
    stamp = datetime.strptime(
        conversation[name + "_date_time"], "%I:%M %p on %d %B, %Y"
    )
    date = stamp.strftime("%Y/%m/%d (%a) %H:%M")
    lines = [date + "\n"]
    lengths = []
    for turn in conversation[name]:
        if turn["speaker"] not in (
            conversation["speaker_a"],
            conversation["speaker_b"],
        ):
            raise ValueError("Unknown speaker")
        # Both people are human participants. Keep each identity in the quotation.
        text = normalize("NFC", turn["speaker"] + ": " + turn["text"])
        lines.append("user: " + text + "\n")
        lengths.append(len(text))
    return encode(tok, "".join(lines)), lengths


def restore(tok, tape, layout):
    dates, sessions, bounds = [], [], []
    end = 0
    for start, stop, lengths in layout:
        if not end <= start < stop <= tape.size:
            raise ValueError("Overlapping directory")
        end = stop
        text = tok.decode(tape.read(start, stop).tolist(), skip_special_tokens=False)
        stamp, sep, body = text.partition("\n")
        if not sep or (dates and stamp < dates[-1]):
            raise ValueError("Nonchronological input")
        dates.append(stamp)
        turns = []
        for length in lengths:
            if (
                type(length) is not int
                or length <= 0
                or not body.startswith("user: ")
                or body[6 + length : 7 + length] != "\n"
            ):
                raise ValueError("Changed speaker or turn length")
            turns.append({"role": "user", "content": body[6 : 6 + length]})
            body = body[7 + length :]
        if body:
            raise ValueError("Trailing conversation data")
        sessions.append(turns)
        bounds.append((start, stop))
    return bounds, dates, sessions


def archive(items, tok, ids):
    if len(ids) != N or len(items) != 10:
        raise ValueError("Expected ten histories and exactly 4M positions")
    ids = ids.copy()
    layout = []
    for i, item in enumerate(items):
        conversation = item["conversation"]
        parts = []
        for n in range(1, len(conversation) + 1):
            if f"session_{n}" not in conversation:
                break
            parts.append(encode_session(tok, conversation, n))
        # A timestamp without any corresponding messages is not a session.
        session_keys = {
            k
            for k in conversation
            if k.startswith("session_") and not k.endswith("_date_time")
        }
        if (
            session_keys != {f"session_{j + 1}" for j in range(len(parts))}
            or len(parts) < 5
        ):
            raise ValueError("Missing session")
        lo, hi = N * i // len(items), N * (i + 1) // len(items)
        start = lo + (hi - lo - sum(len(p) for p, _ in parts)) // 2
        if start < lo:
            raise ValueError("Conversation exceeds its allocated range")
        entries = []
        for tokens, lengths in parts:
            stop = start + len(tokens)
            ids[start:stop] = tokens
            entries.append((start, stop, lengths))
            start = stop
        layout.append(entries)
    tape = Tape.build([ids])
    if tape.size != N or not np.array_equal(tape.read(0, N), ids):
        raise ValueError("Lossless archive check failed")
    for entries in layout:
        restore(tok, tape, entries)
    return (
        tape,
        layout,
        {
            "verified": N,
            "input_sha256": sha256(ids.tobytes()).hexdigest(),
            "tape_sha256": sha256(tape.data).hexdigest(),
            "archive_bytes": len(tape.data),
            "directory_json_bytes": len(
                json.dumps(layout, separators=(",", ":")).encode()
            ),
            "conversation_tokens": sum(
                b - a for entries in layout for a, b, _ in entries
            ),
            "directory_sha256": fingerprint(layout),
            "sessions": sum(map(len, layout)),
            "messages": sum(len(t) for entries in layout for _, _, t in entries),
        },
    )


def query(reader, tape, tok, layout, question):
    """No answers, annotations, question type, summaries or original messages."""
    bounds, dates, sessions = restore(tok, tape, layout)
    hits = rank(sessions, dates, question, dates[-1])[:5]
    reply = answer(
        reader, tape, tok, bounds, dates, sessions, question, dates[-1], hits=hits
    )
    refs = []
    for item in reply["sources"]:
        s, t = item["session"], item["turn"]
        lo, hi = item["span"]
        if (
            s not in hits
            or not bounds[s][0] <= lo < hi <= bounds[s][1]
            or item["text"] not in sessions[s][t]["content"]
            or item["text"]
            not in tok.decode(tape.read(lo, hi).tolist(), skip_special_tokens=False)
        ):
            raise ValueError("Citation outside authorized history")
        refs.append([s, t])
    if bool(refs) != (reply["status"] == "answered"):
        raise ValueError("Missing source or invalid refusal")
    return {
        "hits": hits,
        "cited": refs,
        "status": reply["status"],
        "text": reply["text"],
        "expanded": reply["expanded"],
    }


def score(items, indices, answers):
    result = {str(k): Counter() for k in range(1, 6)}
    positive = Counter()
    for (i, j), row in zip(indices, answers, strict=True):
        c = items[i]["conversation"]
        label = items[i]["qa"][j]
        cat = label["category"]
        attempted = row["status"] == "answered"
        counts = Counter(
            questions=1,
            attempts=int(attempted),
            refusals=int(row["status"] == "unknown"),
            invalid=int(row["status"] not in ("answered", "unknown")),
            expanded=int(row["expanded"]),
            citations=len(row["cited"]),
        )
        if cat != 5:
            need = set(label["evidence"])
            available = {
                t["dia_id"] for h in row["hits"] for t in c[f"session_{h + 1}"]
            }
            refs = {c[f"session_{s + 1}"][t]["dia_id"] for s, t in row["cited"]}
            if not refs <= available:
                raise ValueError("Foreign citation")
            enough = bool(need) and need <= refs
            metrics = evaluate(row["text"], label["answer"])
            hit = attempted and metrics["exact"]
            counts.update(
                exact=int(hit),
                f1_sum=metrics["f1"] if attempted else 0,
                all_retrieved=int(bool(need) and need <= available),
                all_cited=int(enough),
                exact_cited=int(hit and enough),
            )
            positive.update(counts)
        result[str(cat)].update(counts)
    return {"answerable": positive, "adversarial": result["5"], "categories": result}


def run(a):
    if digest(a.data) != DATA:
        raise ValueError("Use the pinned LoCoMo benchmark")
    items = json.loads(a.data.read_bytes())
    indices = sample(items)
    if len(indices) != 98 or len(set(indices)) != len(indices):
        raise ValueError("Incomplete balanced cohort")
    tok = Tokenizer.from_file(str(a.tokenizer))
    _, ids = prepare(tok, N)
    tape, layout, geometry = archive(items, tok, ids)
    jobs = [(i, items[i]["qa"][j]["question"]) for i, j in indices]
    keys = [fingerprint([i, question]) for i, question in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate question")
    del items, ids
    inputs = {
        "data": DATA,
        "tokenizer": digest(a.tokenizer),
        "archive": geometry,
        "questions": len(keys),
        "indices": fingerprint(indices),
        "jobs": fingerprint(keys),
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "conversation_transfer",
                "compact_qa",
                "time_scope",
                "contrast_memory",
                "focused_qa",
                "shortlist",
                "message_rank",
                "bounded_citations",
                "cited_reader",
                "memory_qa",
                "cone",
                "reader_trial",
            )
        },
        "runtime": {
            k: version(k) for k in ("mlx", "mlx-lm", "tokenizers", "transformers")
        },
    }
    if a.preflight:
        return {"inputs": inputs}
    import mlx.core as mx
    from mlx_lm import load

    if json.loads(a.preflight_record.read_bytes()) != {"inputs": inputs}:
        raise ValueError("Trial changed after preflight")
    weights = {
        p.name: digest(p)
        for p in sorted(a.reader.iterdir())
        if p.suffix in (".json", ".jinja", ".safetensors")
    }
    if weights != json.loads(PIN.read_bytes())["sha256"]["reader"]:
        raise ValueError("Wrong reader")
    inputs["reader"] = weights
    private = a.out.with_suffix(".progress.json")
    state = (
        json.loads(private.read_bytes())
        if private.exists()
        else {"inputs": inputs, "rows": {}, "peak_mlx_bytes": 0}
    )
    rows = state["rows"]
    if state["inputs"] != inputs or not set(rows) <= set(keys):
        raise ValueError("Different or corrupt checkpoint")
    mx.set_cache_limit(16 << 20)
    reader = load(str(a.reader))
    for key, (i, question) in zip(keys, jobs, strict=True):
        if key in rows:
            continue
        start = perf_counter()
        choices = query(reader, tape, tok, layout[i], question)
        rows[key] = {**choices, "seconds": perf_counter() - start}
        state["peak_mlx_bytes"] = max(state["peak_mlx_bytes"], mx.get_peak_memory())
        save_progress(private, state)
        print(len(rows), len(keys), round(rows[key]["seconds"], 2), flush=True)
    del reader
    mx.clear_cache()
    ordered = [rows[k] for k in keys]
    frozen = fingerprint(
        [{k: v for k, v in q.items() if k != "seconds"} for q in ordered]
    )
    if digest(a.data) != DATA:
        raise ValueError("Dataset changed during inference")
    return {
        "inputs": inputs,
        "output_sha256": frozen,
        "median_s": median(r["seconds"] for r in ordered),
        "peak_mlx_bytes": state["peak_mlx_bytes"],
        "scores": score(json.loads(a.data.read_bytes()), indices, ordered),
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_MODEL / "tokenizer.json")
    p.add_argument("--reader", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--preflight-record", type=Path)
    args = p.parse_args()
    if args.out.exists() or (not args.preflight and not args.reader):
        p.error("Choose a fresh output and supply a reader for inference")
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
