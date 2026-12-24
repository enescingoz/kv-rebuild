"""Resolve an earlier or later report from independently scored, dated statements.

The caller supplies trusted time, speaker, session and turn metadata for a
single authorized history. A reported fact can describe an earlier event.
"""

import re
from dataclasses import dataclass
from math import isfinite

from contrast_memory_eval import digest
from memory_qa import units
from relation_index import TOKENIZER
from semantic import PassageModel
from turn_calendar import MARKER, timestamp

RANK = "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"
POLICIES = ("strongest", "chronological", "paired", "conservative")
REVOKE = re.compile(
    r"\b(?:retract(?:ed)?|withdraw(?:n)?|disregard|ignore my (?:earlier|last|prior)|"
    r"no longer valid|not sure|do not know|don't know|cancelled|canceled)\b",
    re.IGNORECASE,
)


def ranker(path):
    if (
        digest(path / "model.safetensors") != RANK
        or digest(path / "tokenizer.json") != TOKENIZER
    ):
        raise ValueError("Use the pinned MS MARCO cross-encoder")
    return PassageModel(path, rerank=True)


@dataclass(frozen=True)
class Quote:
    index: int
    start: int
    end: int
    margin: float
    relevance: float


def eligible(records, now):
    by_source = {}
    cutoff = timestamp(now)
    for j, row in enumerate(records):
        if row["role"] not in {"assistant", "user"}:
            raise ValueError("Unknown speaker")
        text = row["text"]
        if row["role"] != "user" or timestamp(row["date"]) > cutoff or not text.strip():
            continue
        if any(MARKER.match(line) for line in text.splitlines()):
            continue
        key = (row["session"], row["turn"], row.get("start", 0), text)
        if key in by_source and records[by_source[key]]["date"] != row["date"]:
            raise ValueError("Conflicting source timestamps")
        by_source.setdefault(key, j)
    return sorted(
        by_source.values(),
        key=lambda j: (records[j]["text"], records[j]["session"], records[j]["turn"]),
    )


def read(question, records, now, reader, model, limit=10):
    """Never use time direction or the answer key to score a passage."""
    active = eligible(records, now)
    if not active:
        return []
    # Shortlist by lexical overlap only when the input exceeds the reading budget.
    from contrast_memory import concepts

    q = set(concepts(question))
    active.sort(key=lambda j: -len(q & set(concepts(records[j]["text"]))))
    active = active[:limit]
    texts = [records[i]["text"] for i in active]
    hits = reader.spans(question, texts)
    # Centre the cross-encoder on the exact proposed answer. Never truncate
    # before checking the original character offsets.
    candidates = []
    for hit in hits:
        if hit.start < 0 or hit.start >= hit.end or hit.end > len(texts[hit.record]):
            raise ValueError("Invalid quote")
        snippet = texts[hit.record][max(0, hit.start - 168) : hit.end + 168]
        pair = (question, snippet)
        if len(model.tok.encode(*pair).ids) <= 512:
            candidates.append((hit, pair))
    if not candidates:
        return []
    scores = model([pair for _, pair in candidates])
    return [
        Quote(active[hit.record], hit.start, hit.end, hit.margin, float(s))
        for (hit, _), s in zip(candidates, scores, strict=True)
    ]


def decide(records, now, quotes, direction, policy):
    if direction not in ("first", "last") or policy not in POLICIES:
        raise ValueError("Unknown reading rule")
    valid = set(eligible(records, now))

    def body(q):
        return records[q.index]["text"]

    def text(q):
        return body(q)[q.start : q.end]

    def stamp(q):
        return timestamp(records[q.index]["date"])

    if any(
        q.index not in valid
        or not (0 <= q.start < q.end <= len(body(q)))
        or not isfinite(q.margin)
        or not isfinite(q.relevance)
        for q in quotes
    ):
        raise ValueError("Invalid or ineligible quote")
    items = [q for q in quotes if q.margin > 0 and units(text(q))]
    if not items:
        return None
    if policy == "strongest":
        return max(items, key=lambda q: q.margin)
    if policy in {"paired", "conservative"}:
        best = max(q.relevance for q in items)
        cutoff = max(-3.0, best - 5.0)
        if policy == "conservative":
            cutoff = max(0.0, best - 3.0)
        items = [
            q
            for q in items
            if q.relevance >= cutoff and (policy != "conservative" or q.margin >= 3.0)
        ]
    if not items:
        return None
    chosen = (min if direction == "first" else max)(map(stamp, items))
    joint = [q for q in items if stamp(q) == chosen]
    if len({tuple(units(text(q))) for q in joint}) > 1:
        return None
    if any(REVOKE.search(body(q)) for q in joint):
        return None
    # A later withdrawal may not itself yield a positive span.
    if direction == "last" and any(
        timestamp(records[j]["date"]) >= chosen and REVOKE.search(records[j]["text"])
        for j in valid
    ):
        return None
    return max(joint, key=lambda q: q.margin + q.relevance)


def prediction(records, chosen):
    return {
        "text": records[chosen.index]["text"][chosen.start : chosen.end]
        if chosen
        else "",
        "indices": [chosen.index] if chosen else [],
        "status": "answered"
        if chosen
        else ("unknown" if records else "insufficient_history"),
        "retried": False,
    }
