"""Search beyond the first excerpts and compare evidence under one tokenizer budget."""

import argparse
import json
import os
from collections import Counter
from math import log
from pathlib import Path
from time import perf_counter
from unicodedata import normalize

from tokenizers import Tokenizer

from broad_evidence import collect, cost, pick, score
from cited_reader import ASSISTANT, prompt, quoted
from cone import Tape
from contrast_memory import concepts
from contrast_memory_eval import digest, stream
from longmemeval import DATA_SHA, prepare
from native import DEFAULT_MODEL
from time_check import checked_pack, fingerprint
from time_pack import inputs
from time_scope import rank, visible
from turn_calendar import timestamp


def full_turns(tok, dates, sessions, hits, now):
    """Build a single known-scope subarchive. Verify all turns before searching."""
    if (
        len(dates) != len(sessions)
        or len(hits) != len(set(hits))
        or not set(hits) <= set(visible(dates, now))
    ):
        raise ValueError("Wrong scope")
    if not hits:
        return []
    blocks = [
        x
        for x, _ in prepare(tok, [dates[i] for i in hits], [sessions[i] for i in hits])
    ]
    tape = Tape.build(blocks)
    records = []
    offset = 0
    for s, block in zip(hits, blocks, strict=True):
        ids = tape.read(offset, offset + len(block)).tolist()
        text = tok.decode(ids, skip_special_tokens=False)
        pos = len(dates[s]) + 1
        if ids != block.tolist() or not text.startswith(dates[s] + "\n"):
            raise ValueError("Archive changed")
        for t, m in enumerate(sessions[s]):
            role = m["role"]
            body = normalize("NFC", m["content"])
            line = f"{role}: {body}\n"
            if role not in ("user", "assistant") or not text.startswith(line, pos):
                raise ValueError("Wrong message boundaries")
            for j in range(0, len(body), 800):
                piece = body[j : j + 800].strip()
                if piece:
                    records.append(
                        {
                            "date": dates[s],
                            "session": s,
                            "turn": t,
                            "role": role,
                            "text": piece,
                            "offset": j,
                        }
                    )
            pos += len(line)
        if pos != len(text):
            raise ValueError("Unassigned text")
        offset += len(block)
    return records


def candidates(records, hits, q, now, links):
    """Select one excerpt per turn. Only actual messages can be cited."""
    focus = set(concepts(q))
    asks_assistant = bool(ASSISTANT.search(q))
    n = len(records)
    words = [set(concepts(r["text"])) for r in records]
    freq = Counter(w for doc in words for w in doc)
    rel = []
    for i, (r, doc) in enumerate(zip(records, words, strict=True)):
        if (
            r["session"] not in hits
            or timestamp(r["date"]) > timestamp(now)
            or r["role"] not in ("user", "assistant")
        ):
            raise ValueError("Unexpected record")
        shared = focus & doc
        weight = sum(log((n + 1) / (1 + freq[w])) for w in sorted(shared))
        factor = 1 if r["role"] == "user" or asks_assistant else 0.1
        rel.append(factor * (len(shared) + 0.18 * weight))
    top = sorted(
        range(n), key=lambda i: (-rel[i], hits.index(records[i]["session"]), i)
    )
    seeds = [i for i in top[:8] if rel[i] > 0 and records[i]["role"] == "user"]
    related = Counter()
    neighbors = set()
    if links:
        for i in seeds:
            r = records[i]
            neighbors.add((r["session"], r["turn"] + 1))
            related.update(
                w for w in words[i] - focus if 2 <= freq[w] <= max(3, n // 15)
            )
    ranked = []
    for i in top:
        r = records[i]
        pair = (r["session"], r["turn"])
        hint = 0.0
        if links and i not in seeds:
            hint = min(1.4, sum(related[w] for w in words[i] if w in related) * 0.35)
            if r["role"] == "assistant" and asks_assistant and pair in neighbors:
                hint += 2
        if r["role"] == "assistant" and not asks_assistant:
            continue
        value = rel[i] + hint + 1.0 / (1 + hits.index(pair[0]))
        ranked.append((-value, hits.index(pair[0]), i))
    seen = set()
    for _, _, i in sorted(ranked):
        pair = records[i]["session"], records[i]["turn"]
        if pair not in seen:
            seen.add(pair)
            yield records[i]


def tokens(tok, records, date, q):
    return len(
        tok.encode(
            prompt(records, date, q)[-1]["content"], add_special_tokens=False
        ).ids
    )


def budgeted(tok, ranked, date, q, budget):
    """Charge the actual serialized message and verify it again after sorting."""
    remaining = budget - tokens(tok, [], date, q)
    if remaining < 0:
        raise ValueError("Question alone exceeds budget")
    chosen = []
    for r in ranked:
        line = f"{len(chosen) + 1}. {quoted(r['date'])} {r['role'].title()}: {quoted(r['text'])}\n"
        size = len(tok.encode(line, add_special_tokens=False).ids)
        if size <= remaining:
            chosen.append(r)
            remaining -= size
        if remaining < 15:
            break
    while True:
        ordered = sorted(chosen, key=lambda r: (r["date"], r["session"], r["turn"]))
        if tokens(tok, ordered, date, q) <= budget:
            return ordered
        chosen.pop()


def compare(tok, reader_tok, case, q, date, dates, sessions):
    if case["question"] != q or case["date"] != date:
        raise ValueError("Prompt mismatch")
    hits, records = collect(tok, case, q, date, dates, sessions)
    core = pick(records, hits, date, q, cost(case["records"], date, q), False)
    limit = tokens(reader_tok, core, date, q)
    more = rank(sessions, dates, q, date)[:20]
    if more[:10] != hits:
        raise ValueError("Changed rank")
    pool = full_turns(tok, dates, sessions, more, date)
    arms = {"five": case["records"], "ten_overlap": core}
    for k in (10, 20):
        rows = [r for r in pool if r["session"] in more[:k]]
        for links in (False, True):
            order = candidates(rows, more[:k], q, date, links)
            arms[("linked" if links else "text") + str(k)] = budgeted(
                reader_tok, order, date, q, limit
            )
    return arms


def run(args):
    start = perf_counter()
    base = checked_pack(args.pack, args.manifest)
    if digest(args.data) != DATA_SHA or digest(args.tokenizer) != base["tokenizer"]:
        raise ValueError("Unrecognized data")
    tok = Tokenizer.from_file(str(args.tokenizer))
    reader_tok = Tokenizer.from_file(str(args.reader_tokenizer))
    pending = []
    costs = Counter()
    for i, (row, sample) in enumerate(
        zip(stream(args.data), base["samples"], strict=True)
    ):
        q, date, dates, sessions = inputs(row)
        arms = compare(tok, reader_tok, sample, q, date, dates, sessions)
        result = {}
        for k, chosen in arms.items():
            size = tokens(reader_tok, chosen, date, q)
            if (
                k != "five"
                and k != "ten_overlap"
                and size > result["ten_overlap"]["tokens"]
            ):
                raise ValueError("Exceeded reader budget")
            costs[k] += size
            result[k] = {
                "sources": [(r["session"], r["turn"]) for r in chosen],
                "chars": cost(chosen, date, q),
                "tokens": size,
                "hash": fingerprint(prompt(chosen, date, q)),
            }
        pending.append(result)
        if (i + 1) % 25 == 0:
            print(i + 1, round(perf_counter() - start, 1), flush=True)
    frozen = fingerprint(pending)
    totals = score(args.data, pending)
    paired = score(args.data, [{**r, "five": r["ten_overlap"]} for r in pending])
    return {
        "selection_sha256": frozen,
        "data_sha256": DATA_SHA,
        "code": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "evidence_completion",
                "broad_evidence",
                "time_pack",
                "cited_reader",
                "contrast_memory",
            )
        },
        "reader_tokenizer": digest(args.reader_tokenizer),
        "pack_sha256": digest(args.pack),
        "tokens": costs,
        "scores": totals,
        "vs_ten": {
            k: {"gained": v["gained"], "lost": v["lost"]}
            for k, v in paired["eligible"].items()
            if k != "five"
        },
        "seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "pack", "manifest", "reader-tokenizer", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_MODEL / "tokenizer.json")
    args = p.parse_args()
    if args.out.exists():
        p.error("Output exists")
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["scores"]["eligible"])
