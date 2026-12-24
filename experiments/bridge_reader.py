"""Resolve a dated relationship, then look up a property of the resolved entity."""

import re
from dataclasses import dataclass
from unicodedata import normalize

from elapsed_time import terms
from turn_calendar import timestamp

PERSON = re.compile(r"\b(?:my|our|I|we)\b", re.IGNORECASE)
NAME = re.compile(r"(?<![\w-])[A-Z][\w'-]*(?: [A-Z][\w'-]*)*")
INTRO = re.compile(
    r"^(?:(?:A|An|I|My|We|The|Our|Now|Today|On|From|Since|This|For|At|In|As|New|Earlier|Currently|Last|Update|Correction|Yesterday|It)\b[ ,:]*)+"
)
SKIP = re.compile(
    r"\b(?:if|might|planning to|will|maybe|would|used to|no longer|previously|not|isn['’]t)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Entry:
    stamp: str
    role: str
    body: str


@dataclass(frozen=True)
class Link:
    index: int
    start: int
    end: int


@dataclass(frozen=True)
class Answer:
    text: str
    support: tuple[Link, ...]


def key(text):
    return " ".join(re.findall(r"\w+", normalize("NFC", text).casefold()))


def mentioned(value, body):
    normalized = key(value)
    return bool(normalized) and f" {normalized} " in f" {key(body)} "


def names(text):
    for m in NAME.finditer(text):
        s = INTRO.sub("", m[0])
        if len(s) > 1 and s.lower() not in ("the", "it", "my", "today"):
            yield m.end() - len(s), m.end()


def scoped(entries, now):
    cutoff = timestamp(now)
    if any(e.role not in ("user", "assistant") for e in entries):
        raise ValueError("Untrusted role")
    return [
        i
        for i, e in enumerate(entries)
        if timestamp(e.stamp) <= cutoff
        and e.role == "user"
        and "?" not in e.body
        and not SKIP.search(e.body)
    ]


def value(entries, pointer):
    e = entries[pointer.index]
    if not 0 <= pointer.start < pointer.end <= len(e.body):
        raise ValueError("Source range outside the original turn")
    return e.body[pointer.start : pointer.end]


def latest(entries, choices):
    if not choices:
        return None
    when = max(timestamp(entries[p.index].stamp) for p in choices)
    current = [p for p in choices if timestamp(entries[p.index].stamp) == when]
    if len({key(value(entries, p)) for p in current}) != 1:
        return None
    return current[0]


def participant(entries, ids, question):
    """Resolve the subject before inspecting whether it has an available property."""
    focus = terms(question)
    candidates = []
    for i in ids:
        message = entries[i].body
        overlap = terms(message) & focus
        personal = bool(PERSON.search(message))
        if not overlap and not personal:
            continue
        for a, b in names(message):
            if mentioned(message[a:b], question):
                continue
            priority = len(overlap) + 2 * personal
            candidates.append((priority, Link(i, a, b)))
    if not candidates:
        return None
    best = max(s for s, _ in candidates)
    return latest(entries, [p for s, p in candidates if s >= max(1, best - 1)])


def read(reader, entries, ids, question, dated, exclude=None):
    hits = reader.spans(question, [entries[i].body for i in ids])
    choices = []
    for h in hits:
        if h.margin <= 0:
            continue
        link = Link(ids[h.record], h.start, h.end)
        if exclude and mentioned(exclude, value(entries, link)):
            continue
        if not dated:
            return link
        choices.append(link)
    return latest(entries, choices)


def answer(reader, entries, question, now, *, mode="join", plan=None):
    """One owner per request. Only the diagnostic 'plan' mode receives subquestions."""
    ids = scoped(entries, now)
    if mode == "direct":
        p = read(reader, entries, ids, question, False)
        return Answer(value(entries, p), (p,)) if p else None
    if mode == "plan":
        if not plan or plan[1].count("{bridge}") != 1:
            raise ValueError("Expected two subquestions and one entity placeholder")
        first = read(reader, entries, ids, plan[0], True)
    elif mode == "join":
        first = participant(entries, ids, question)
    else:
        raise ValueError("Unknown method")
    if not first:
        return None
    entity = value(entries, first)
    linked = [i for i in ids if i != first.index and mentioned(entity, entries[i].body)]
    if not linked:
        return None
    if mode == "plan":
        second = plan[1].replace("{bridge}", entity)
    else:
        second = f"{question.rstrip('?')} ({entity})?"
    last = read(reader, entries, linked, second, True, exclude=entity)
    return Answer(value(entries, last), (first, last)) if last else None
