"""Paired, changed-fact stress test for the event reader on two fresh 4M tapes."""

import argparse
import json
import random
from dataclasses import asdict
from hashlib import sha256
from itertools import chain
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from ask_history import matches
from check_seek import SEED, N, source
from cone import PAGE, Tape
from eval_events import digest
from event_memory import EventMemory, build_events
from evidence_cases import _MONTHS, _PEOPLE, _TEAMS, CITIES, Case, _epochs
from experiment import encode
from native import DEFAULT_MODEL
from semantic import PassageModel, words

# Distinct from both original subject lists. No case-insensitive word shared
# between a paraphrase and its supporting statement, including stopwords.
SUBJECTS = {
    "beekeeping": "raising honeybees",
    "snow removal": "clearing icy streets after winter storms",
    "cafeteria pricing": "setting meal costs at work",
    "lost property": "belongings left behind by visitors",
    "rail maintenance": "repairing railway tracks",
    "vision screening": "eyesight checks",
    "music tuition": "learning to play instruments",
    "bicycle rentals": "hiring bikes",
    "language classes": "courses teaching foreign tongues",
    "animal rescue": "saving abandoned pets",
    "art restoration": "repairing damaged paintings",
    "blood donation": "collecting plasma from volunteers",
    "lighting design": "planning where lamps should go",
    "drought relief": "helping farmers during prolonged dry spells",
    "maritime safety": "preventing accidents at sea",
    "fare collection": "taking payments from passengers",
    "wastewater treatment": "purifying sewage",
    "nutrition counseling": "dietary guidance",
    "refugee housing": "shelter offered to displaced families",
    "museum admission": "entry tickets to exhibits",
    "battery disposal": "discarding spent power cells",
    "orchard pruning": "trimming branches on fruit trees",
    "dental care": "keeping teeth healthy",
    "carpooling": "sharing rides to work",
    "internet service": "broadband connectivity",
    "earthquake preparedness": "getting ready before seismic disasters",
    "kitchen ventilation": "extracting fumes from cooking areas",
    "wildlife conservation": "protecting endangered species",
    "package tracking": "monitoring parcels in transit",
    "marine research": "scientific studies of oceans",
    "handwriting analysis": "examining penmanship",
    "waterproofing": "preventing leaks when it rains",
}

DISTRACTORS = [
    "honey sales",
    "street sweeping",
    "meal vouchers",
    "property valuation",
    "station signage",
    "screen repairs",
    "instrument rentals",
    "bicycle repairs",
    "dictionary sales",
    "pet food",
    "art auctions",
    "medical supplies",
    "lamp repairs",
    "emergency irrigation",
    "ship repairs",
    "fare discounts",
    "water supply",
    "school lunches",
    "apartment sales",
    "museum security",
    "electric vehicles",
    "fruit exports",
    "dental insurance",
    "bus routes",
    "phone coverage",
    "earthquake insurance",
    "kitchen utensils",
    "endangered languages",
    "package returns",
    "fishing licenses",
    "handwriting lessons",
    "roof construction",
]


def journal(changed):
    """Keep question selection, teams and dates fixed. Rotate every answer.

    One of the two possible support records for each extra distractor is
    missing, so exact-subject questions can have no supported answer.
    """
    rng = random.Random(SEED + 91)
    subjects = [*SUBJECTS, *DISTRACTORS]
    rng.shuffle(subjects)
    assignments = {}
    epochs = [[] for _ in range(8)]
    for topic, team in zip(subjects, rng.sample(_TEAMS, len(subjects)), strict=True):
        staff = rng.sample(_PEOPLE, 5)
        cities = rng.sample(CITIES, 2)
        if changed:
            staff = staff[1:] + staff[:1]
            cities.reverse()
        dates = sorted(rng.sample(range(12), 3))
        records = [
            f"In {_MONTHS[month]}, the on-call contact for {topic} became {who}."
            for month, who in zip(dates, staff[:3], strict=True)
        ] + [
            f"Team {team} audits {topic}.",
            f"Team {team} is based in {cities[0]}.",
            f"The manager for {topic} is {staff[3]}.",
            f"The deputy for {topic} is {staff[4]}.",
            f"Team {team} held a workshop in {cities[1]}.",
        ]
        positions = _epochs(rng)
        if topic in SUBJECTS:
            # The last logged update is *never* the most recent by date.
            positions[:3] = [positions[1], positions[2], positions[0]]
        assignments[topic] = (records, staff, cities)
        for i, (epoch, text) in enumerate(zip(positions, records, strict=True)):
            if topic in DISTRACTORS and i == (5 if DISTRACTORS.index(topic) % 2 else 7):
                continue
            epochs[epoch].append(text)
    for epoch in epochs:
        rng.shuffle(epoch)
    return list(chain.from_iterable(epochs)), assignments


def questions(rows, spans):
    items = []

    def add(kind, q, value, *entries):
        if kind == "paraphrase" and set(words(q.lower())) & set(
            words(entries[0].lower())
        ):
            raise ValueError("Shared word in paraphrase")
        items.append(Case(kind, q, value, tuple(spans[text] for text in entries)))

    for i, (topic, alias) in enumerate(SUBJECTS.items()):
        entries, people, cities = rows[topic]
        deputy = i % 2
        prev = (i // 2) % 2
        workshop = (i // 4) % 2
        add(
            "paraphrase",
            f"Who acts as second in command on {alias}?"
            if deputy
            else f"Who oversees {alias}?",
            people[3 + deputy],
            entries[5 + deputy],
        )
        add(
            "temporal",
            f"Who was the on-call contact for {topic} just before the latest change?"
            if prev
            else f"Who is the current on-call contact for {topic}?",
            people[2 - prev],
            *entries[:3],
        )
        add(
            "multihop",
            f"In what city did the team auditing {topic} hold a workshop?"
            if workshop
            else f"In what city is the team auditing {topic} based?",
            cities[workshop],
            entries[3],
            entries[7 if workshop else 4],
        )
        add(
            "reworded",
            f"Who deputizes on {alias}?" if deputy else f"Who manages {alias}?",
            people[3 + deputy],
            entries[5 + deputy],
        )
    for i, topic in enumerate(DISTRACTORS):
        add(
            "absent",
            f"Who oversees {topic}?"
            if i % 2
            else f"In what city did the team auditing {topic} hold a workshop?",
            "Unknown",
        )
    random.Random(SEED + 92).shuffle(items)
    return items


def fixture(tok, background, changed):
    stream = background.copy()
    entries, rows = journal(changed)
    rng = random.Random(SEED + 93)
    prefix = encode(tok, "\n# ")
    suffix = encode(tok, "\n")
    spans = {}
    for i, text in enumerate(entries):
        body = encode(tok, text)
        doc = prefix + body + suffix
        left = i * len(stream) // len(entries)
        right = (i + 1) * len(stream) // len(entries)
        # Identical start offsets even when the replacement has more tokens.
        if len(doc) > 120:
            raise ValueError("Record exceeds reserved positions")
        pos = rng.randint(left, right - 120)
        stream[pos : pos + len(doc)] = doc
        a = pos + len(prefix)
        spans[text] = (a, a + len(body))
    return Tape.build([stream]), questions(rows, spans)


def evaluate(tok, tape, cases, encoder):
    start = perf_counter()
    blob = build_events(tok, tape, encoder)
    reader = EventMemory(tok, tape, blob, encoder)
    metrics = {
        "tokens": tape.size,
        "archive_bytes": len(tape.data),
        "index_bytes": len(blob),
        "archive_sha256": sha256(tape.data).hexdigest(),
        "index_s": perf_counter() - start,
    }
    rows = []
    for case in cases:
        start = perf_counter()
        answer = reader.ask(case.question)
        elapsed = perf_counter() - start
        supported = set(case.evidence).issubset(answer.evidence)
        correct = matches(answer.answer, case.answer)
        rows.append(
            {
                "kind": case.kind,
                "answer": case.answer,
                "evidence": case.evidence,
                "reply": asdict(answer),
                "supported": supported,
                "correct": correct,
                "passed": correct and supported,
                "ms": round(1000 * elapsed, 3),
            }
        )
    metrics["median_ms"] = float(np.median([row["ms"] for row in rows]))
    return metrics, rows


def paired(questions, base, changed):
    summary = {}
    pairs = []
    for q, a, b in zip(questions, base, changed, strict=True):
        kind = a["kind"]
        if kind != b["kind"] or ((a["answer"] == b["answer"]) != (kind == "absent")):
            raise ValueError("Unexpected counterfactual")
        counts = summary.setdefault(
            kind, {"n": 0, "original": 0, "changed": 0, "both": 0}
        )
        counts["n"] += 1
        counts["original"] += int(a["passed"])
        counts["changed"] += int(b["passed"])
        counts["both"] += int(a["passed"] and b["passed"])
        pairs.append({"question": q, "original": a, "changed": b})
    return summary, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, default=N)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--dense", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if (
        not PAGE <= args.tokens <= N
        or args.out.exists()
        or not args.out.parent.is_dir()
    ):
        p.error("Use 65,536 to 4,194,304 tokens and an unused output path")
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    background = np.fromiter(
        chain.from_iterable(source(tok, "python", args.tokens)),
        dtype="<u4",
        count=args.tokens,
    )
    encoder = PassageModel(args.dense)
    original, qs = fixture(tok, background, False)
    changed, alt = fixture(tok, background, True)
    keys = [q.question for q in qs]
    if keys != [q.question for q in alt]:
        raise RuntimeError("Question mismatch")
    m1, r1 = evaluate(tok, original, qs, encoder)
    m2, r2 = evaluate(tok, changed, alt, encoder)
    summary, pairs = paired(keys, r1, r2)
    report = {
        "solver_sha256": digest(Path(__file__).with_name("event_memory.py")),
        "encoder_sha256": digest(args.dense / "model.safetensors"),
        "original": m1,
        "changed": m2,
        "summary": summary,
        "pairs": pairs,
    }
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
