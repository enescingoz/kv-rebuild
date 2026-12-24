"""Search a single 4M-token timeline for changing relationships and their properties."""

import argparse
import json
import os
import random
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

from tokenizers import Tokenizer

from bridge_reader import Entry, key
from bridge_trial import CASES
from chain_search import seek
from contrast_memory_eval import digest
from link_trial import FRESH
from native import DEFAULT_MODEL
from span_reader import VOCAB, WEIGHTS, SpanReader
from turn_archive import Timeline, pack

BLIND = CASES.with_name("bridges3.json")
SEED = 937381
SIZE = 4194304
START = datetime(2024, 1, 1)
TESTS = {
    "previous": 30,
    "missing": 60,
    "current": 90,
    "paraphrase": 90,
    "withdrawn": 120,
}
TOPICS = (
    "garden",
    "pantry",
    "craft",
    "woodwork",
    "reading",
    "fitness",
    "books",
    "errands",
    "league",
    "pottery",
    "classes",
    "sailing",
    "dance",
    "drawing",
    "birdwatching",
    "bakery",
    "travel",
    "transport",
    "delivery",
    "bicycle",
    "picnic",
    "climbing",
    "studio",
    "market",
    "lessons",
    "board games",
    "coffee",
    "camping",
    "museum",
    "workshop",
)
TASKS = (
    "refill the storage bins",
    "clean the windows",
    "check the supply order",
    "clear out the old notes",
    "compare prices",
    "fold the receipts",
    "change the sign",
    "check the lamp",
    "switch the labels",
    "call the office",
    "reserve a spot",
    "review the checklist",
)
TYPES = ("red", "green", "yellow", "teal", "blue", "gray", "purple", "black", "white")


def stamp(day, minute=0):
    return (START + timedelta(days=day, minutes=minute)).strftime("%Y/%m/%d (%a) %H:%M")


def timeline(cases, rng):
    """Include obsolete, current, retracted and assistant-only records in shuffled storage."""
    entries = []
    for i, c in enumerate(cases):

        def put(day, j, e, owner=i):
            role, body = e
            when = stamp(day + rng.randrange(20), rng.randrange(1440))
            entries.append(((owner, j), Entry(when, role, body)))

        for j, day in enumerate((1, 33, 1, 63, 1)):
            put(day, j, c["events"][j])
        put(42, 5, ("assistant", c["events"][3][1]))
        put(93, 6, ("user", f"I no longer have any arrangement with {c['new']}."))
    return entries


def noise(rng, i):
    topic = rng.choice(TOPICS)
    body = (
        f"I used the {rng.choice(TYPES)} notebook for my {topic} checklist, entry {i}. "
        f"We still need to {rng.choice(TASKS)} and {rng.choice(TASKS)} before the next meeting. "
        f"I put the receipt for {rng.randrange(3, 997)} units in drawer {rng.randrange(1, 200)}. "
        f"The {rng.choice(TOPICS)} list stays in a separate folder."
    )
    return Entry(
        stamp(rng.randrange(-360, 90), rng.randrange(1440)),
        "user" if rng.random() < 0.8 else "assistant",
        body,
    )


def messages(tok, cases, size):
    rng = random.Random(SEED)
    source = timeline(cases, rng)

    def lengths(items):
        return [
            len(enc.ids)
            for enc in tok.encode_batch(
                [e.body for e in items], add_special_tokens=False
            )
        ]

    remaining = size - sum(lengths([e for _, e in source]))
    if remaining < 0:
        raise ValueError("Insufficient archive space")
    index = 0
    while remaining > 128:
        chunk = [noise(rng, index + i) for i in range(512)]
        for n, e in zip(lengths(chunk), chunk, strict=True):
            if n > remaining:
                raise ValueError("Unexpected filler length")
            source.append((None, e))
            index += 1
            remaining -= n
            if remaining <= 128:
                break
    if remaining:
        last = Entry(stamp(-1), "user", " note" * remaining)
        if lengths([last]) != [remaining]:
            raise ValueError("Wrong final padding length")
        source.append((None, last))
    rng.shuffle(source)
    truth = {k: j for j, (k, _) in enumerate(source) if k is not None}
    return [e for _, e in source], truth, index, remaining


def evaluate(cases, truth, answers, indices):
    totals = {v: Counter() for v in TESTS}
    families = 0
    for i in indices:
        c = cases[i]
        passed = True
        for v, out in answers[i].items():
            t = totals[v]
            t["cases"] += 1
            t[out.outcome] += 1
            if v in ("missing", "withdrawn"):
                t["refused"] += not out.answer
                passed &= not out.answer
                continue
            a, b = (0, 2) if v == "previous" else (1, 3)
            expected = (truth[(i, a)], truth[(i, b)])
            found = set(expected) <= set(out.candidates)
            t["both_retrieved"] += found
            correct = bool(out.answer) and key(out.answer) == key(
                c["before" if a == 0 else "after"]
            )
            t["exact"] += correct
            both = (
                correct
                and tuple(x.row for x in out.citations) == expected
                and key(out.citations[0].text) == key(c["old" if a == 0 else "new"])
                and out.answer == out.citations[1].text
            )
            t["exact_both"] += both
            passed &= both
        families += passed
    return {"families": families, "variants": totals}


def run(args):
    begin = perf_counter()
    tok = Tokenizer.from_file(str(args.tokenizer))
    paths = [CASES, FRESH] + ([BLIND] if args.blind else [])
    cases = [row for path in paths for row in json.loads(path.read_bytes())]
    if len(cases) != (96 if args.blind else 64):
        raise ValueError("Missing stories")
    entries, truth, n, pad = messages(tok, cases, args.size)
    blob = pack(tok, entries)
    del entries
    if args.save:
        with args.save.open("xb") as f:
            f.write(blob)
    archive = Timeline(tok, blob)
    if archive.tape.size != args.size:
        raise ValueError("Length mismatch")
    built = perf_counter() - begin
    print("open", archive.sizes, n, round(built, 2), flush=True)
    model = SpanReader(args.reader)
    answers = {}
    times = []
    for i, c in enumerate(cases):
        answers[i] = {}
        for v, day in TESTS.items():
            q = c["paraphrase" if v == "paraphrase" else "question"]
            when = stamp(day)
            start = perf_counter()
            result = seek(archive, model, q, when)
            times.append(perf_counter() - start)
            answers[i][v] = result
        if (i + 1) % 8 == 0:
            print(i + 1, len(cases), round(sum(times), 2), flush=True)
    frozen = sha256(
        json.dumps(answers, sort_keys=True, default=asdict).encode()
    ).hexdigest()
    groups = {"development": range(64)}
    if args.blind:
        groups["fresh"] = range(64, 96)
    scores = {k: evaluate(cases, truth, answers, ids) for k, ids in groups.items()}
    return {
        "tokens_verified": args.size,
        "noise": n,
        "padding_tokens": pad,
        "messages": len(archive.meta),
        "sizes": archive.sizes,
        "archive_sha256": sha256(blob).hexdigest(),
        "decisions_sha256": frozen,
        "scores": scores,
        "quotes_verified": sum(
            len(x.citations) for d in answers.values() for x in d.values()
        ),
        "build_s": built,
        "median_s": median(times),
        "p95_s": sorted(times)[int(0.95 * len(times))],
        "seconds": perf_counter() - begin,
        "fixtures": {p.name: digest(p) for p in paths},
        "tokenizer": digest(args.tokenizer),
        "weights": WEIGHTS,
        "vocab": VOCAB,
        "code": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "chain_search",
                "chain_trial",
                "turn_archive",
                "current_link",
                "bridge_reader",
                "span_reader",
                "contrast_memory",
                "cone",
            )
        },
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_MODEL / "tokenizer.json")
    p.add_argument("--size", type=int, default=SIZE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blind", action="store_true")
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    if args.out.exists() or (
        args.save and (args.save.exists() or args.save.resolve() == args.out.resolve())
    ):
        p.error("Use new, distinct paths")
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
