"""Trade low-ranked excerpts for more sessions under the same per-question character limit."""

import argparse
import json
import os
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer

from amount_memory import SCREEN
from cited_reader import prompt, quoted, session_messages
from cone import Tape
from contrast_memory import concepts
from contrast_memory_eval import digest, stream
from longmemeval import DATA_SHA, prepare
from native import DEFAULT_MODEL
from time_check import checked_pack
from time_pack import inputs
from time_scope import rank, visible
from turn_calendar import timestamp


def cost(records, date, q):
    return len(prompt(records, date, q)[-1]["content"])


def pick(records, hits, date, q, budget, diverse):
    """Only compare eligible excerpts. Charge for speaker, timestamp, quoting and ID."""
    if len(set(hits)) != len(hits):
        raise ValueError("Duplicate sessions")
    target = set(concepts(q))
    ranking = []
    seen = Counter()
    for i, r in enumerate(records):
        if r["session"] not in hits or timestamp(r["date"]) > timestamp(date):
            raise ValueError("Wrong owner or time range")
        score = len(set(concepts(r["text"])) & target)
        ranking.append((-score, hits.index(r["session"]), i))
    ordered = []
    for score, s, i in sorted(ranking):
        # Give every relevant session a first chance, with no reservation for empty matches.
        priority = seen[s] if diverse and score < 0 else len(records)
        ordered.append((priority, score, s, i))
        seen[s] += 1
    selected = []
    left = budget - cost([], date, q)
    for *_, i in sorted(ordered):
        r = records[i]
        line = f"{len(selected) + 1}. {quoted(r['date'])} {r['role'].title()}: {quoted(r['text'])}\n"
        if len(line) <= left:
            selected.append(i)
            left -= len(line)
    chosen = [records[i] for i in sorted(selected)]
    if cost(chosen, date, q) > budget:
        raise ValueError("Prompt exceeded original character limit")
    return chosen


def collect(tok, case, q, date, dates, sessions):
    hits = rank(sessions, dates, q, date)[:10]
    if (
        hits[:5] != case["hits"]
        or len(hits) != len(set(hits))
        or not set(hits) <= set(visible(dates, date))
    ):
        raise ValueError("Ranking mismatch")
    records = list(case["records"])
    if len(hits) > 5:
        extra = hits[5:]
        chunks = [
            ids
            for ids, _ in prepare(
                tok, [dates[j] for j in extra], [sessions[j] for j in extra]
            )
        ]
        tape = Tape.build(chunks)
        a = 0
        for offset, (j, ids) in enumerate(zip(extra, chunks, strict=True), 5):
            b = a + len(ids)
            for msg in session_messages(
                tape, tok, (a, b), j, dates[j], sessions[j], q, offset
            ):
                records.append({**asdict(msg), "source": "extra"})
            a = b
    records.sort(key=lambda r: (r["date"], r["session"], r["turn"], r["span"][0]))
    return hits, records


def generate(args, tok, base):
    pending = []
    for i, row in enumerate(stream(args.data)):
        q, date, dates, sessions = inputs(row)
        case = base[i]
        if q != case["question"] or date != case["date"]:
            raise ValueError("Wrong prompt")
        hits, records = collect(tok, case, q, date, dates, sessions)
        budget = cost(case["records"], date, q)
        arms = {"five": case["records"], "ten_unlimited": records}
        for diverse, key in ((False, "ten_overlap"), (True, "ten_diverse")):
            arms[key] = pick(records, hits, date, q, budget, diverse)
        pending.append(
            {
                k: {
                    "sources": [(r["session"], r["turn"]) for r in selected],
                    "chars": cost(selected, date, q),
                }
                for k, selected in arms.items()
            }
        )
        if (i + 1) % 100 == 0:
            print("Prepared", i + 1, flush=True)
    return pending


def score(data, pending):
    counts = {}
    for row, arms in zip(stream(data), pending, strict=True):
        names = row["haystack_session_ids"]
        allowed = set(visible(row["haystack_dates"], row["question_date"]))
        if any(s not in allowed for arm in arms.values() for s, _ in arm["sources"]):
            raise ValueError("Future evidence in a prompt")
        required = set(row["answer_session_ids"])
        missing = row["question_id"].endswith("_abs")
        eligible = required <= {names[j] for j in allowed}
        categories = ["all"]
        if not missing:
            categories.append("eligible" if eligible else "future_required")
            if SCREEN.search(row["question"]):
                categories.append("counts")
        else:
            categories.append("missing")
        full = {}
        for k, arm in arms.items():
            marked = {
                names[s]
                for s, t in arm["sources"]
                if row["haystack_sessions"][s][t].get("has_answer") is True
            }
            full[k] = not missing and bool(required) and required <= marked
        for group in categories:
            totals = counts.setdefault(group, {})
            for k, arm in arms.items():
                totals.setdefault(k, Counter()).update(
                    rows=1,
                    chars=arm["chars"],
                    records=len(arm["sources"]),
                    complete=int(full[k]),
                    gained=int(full[k] and not full["five"]),
                    lost=int(full["five"] and not full[k]),
                )
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pack", "manifest", "data", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_MODEL / "tokenizer.json")
    args = p.parse_args()
    start = perf_counter()
    pack = checked_pack(args.pack, args.manifest)
    if digest(args.data) != DATA_SHA or digest(args.tokenizer) != pack["tokenizer"]:
        raise ValueError("Wrong corpus or tokenizer")
    tok = Tokenizer.from_file(str(args.tokenizer))
    pending = generate(args, tok, pack["samples"])
    frozen = sha256(json.dumps(pending, sort_keys=True).encode()).hexdigest()
    totals = score(args.data, pending)
    result = {
        "code_sha256": digest(Path(__file__)),
        "pack_sha256": digest(args.pack),
        "dataset_sha256": DATA_SHA,
        "selection_sha256": frozen,
        "seconds": perf_counter() - start,
        "scores": totals,
    }
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(totals["eligible"])


if __name__ == "__main__":
    os.umask(0o077)
    main()
