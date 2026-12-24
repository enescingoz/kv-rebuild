"""Resolve a personal assignment independently of the availability of its details."""

import re

from bridge_reader import (
    PERSON,
    SKIP,
    Answer,
    Link,
    key,
    latest,
    mentioned,
    names,
    read,
    value,
)
from elapsed_time import terms
from turn_calendar import timestamp

QUOTED = re.compile(r"""["“‘`]([^"”’`\n]{1,80})["”’`]""")
HANDLE = re.compile(r"(?<!\w)(?:[@#][\w.-]+|[\w-]*\d[\w-]*|[a-z]+[-_][\w-]+)\b")
TAIL = re.compile(
    r"\b(?:is|at|to|from|named|called|with|by|use|chose|picked|joined|hired)\s+(?:the )?([\w'-]+(?: [\w'-]+){0,3})[.!]?$",
    re.IGNORECASE,
)
REVOKE = re.compile(
    r"\b(?:no longer|not|isn['’]t|stopped|left|cancelled|canceled|ended|quit|revoked|no more|lost|resigned|dropped|don['’]t|never|don’t|no|won['’]t)\b",
    re.IGNORECASE,
)
PREFIX = re.compile(
    r"^(?:(?:in|by|near|on|under|at|inside|from|to|the|a|an)\s+)+", re.IGNORECASE
)


def scope(entries, now):
    cutoff = timestamp(now)
    if any(e.role not in ("user", "assistant") for e in entries):
        raise ValueError("Untrusted role")
    return [
        i
        for i, e in enumerate(entries)
        if e.role == "user" and timestamp(e.stamp) <= cutoff and "?" not in e.body
    ]


def candidates(text, question):
    """Preserve source offsets. Do not use later properties to infer the new name."""
    quoted = [m.span(1) for m in QUOTED.finditer(text)]
    spans = list(names(text)) + [m.span() for m in HANDLE.finditer(text)]
    spans = [
        s
        for s in spans
        if not any(a <= s[0] and b >= s[1] and (a, b) != s for a, b in spans)
    ]
    if quoted:
        spans = quoted
    if not spans:
        m = TAIL.search(text)
        if m and not PERSON.search(m[1]):
            spans = [m.span(1)]
    for a, b in sorted(set(spans)):
        entity = text[a:b]
        if (
            not mentioned(entity, question)
            and terms(entity)
            and not PERSON.fullmatch(entity)
        ):
            yield a, b


def binding(entries, ids, question):
    focus = terms(question)
    options = []
    barriers = []
    for i in ids:
        text = entries[i].body
        overlap = terms(text) & focus
        personal = PERSON.search(text)
        if REVOKE.search(text):
            barriers.append((i, overlap))
            continue
        if not personal or SKIP.search(text):
            continue
        # First-person assertions take precedence over incidental references to a group.
        primary = (
            personal.start() == 0
            or personal[0].lower() != "our"
            or not re.search(
                r"\b(?:at|in|on|with|for)\s+$", text[: personal.start()], re.IGNORECASE
            )
        )
        for a, b in candidates(text, question):
            options.append((int(primary), len(overlap), Link(i, a, b)))
    if not options:
        return None
    level = max(t for t, _, _ in options)
    pool = [(s, link) for t, s, link in options if t == level]
    # Resolve by time across plausible paraphrases. Never fall back because a
    # newer subject lacks a property or its only evidence comes from the future.
    threshold = 1 if any(s for s, _ in pool) else 0
    chosen = latest(entries, [link for s, link in pool if s >= threshold])
    if not chosen:
        return None
    for i, overlap in barriers:
        if timestamp(entries[i].stamp) >= timestamp(entries[chosen.index].stamp) and (
            overlap or mentioned(value(entries, chosen), entries[i].body)
        ):
            return None
    return chosen


def tidy(body, start, end):
    """Prefer the noun phrase inside a returned prepositional phrase."""
    prefix = PREFIX.match(body[start:end])
    if prefix and prefix.end() < end - start:
        start += prefix.end()
    # Keep the unit in a numbered identifier such as "room twelve".
    if re.fullmatch(
        r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)",
        body[start:end],
        re.IGNORECASE,
    ):
        preceding = re.search(
            r"\b(room|unit|gate|route|platform|bay|channel|cabin|lot|block|terminal|line|aisle|lane|floor|desk|shelf|seat|table|zone|bus|track|stop|number)\s+$",
            body[:start],
            re.IGNORECASE,
        )
        if preceding:
            start = preceding.start()
    return start, end


def resolve(reader, entries, question, now):
    ids = scope(entries, now)
    first = binding(entries, ids, question)
    if first is None:
        return None
    name = value(entries, first)
    related = [j for j in ids if j != first.index and mentioned(name, entries[j].body)]
    if not related:
        return None
    usable = [
        i
        for i in related
        if not REVOKE.search(entries[i].body) and not SKIP.search(entries[i].body)
    ]
    if not usable:
        return None
    query = f"{question.rstrip('?')} ({name})?"
    last = read(reader, entries, usable, query, True, exclude=name)
    if last is None:
        return None
    # A newer cancellation or unreadable conflicting report cannot be ignored.
    if any(
        timestamp(entries[i].stamp) >= timestamp(entries[last.index].stamp)
        and (
            REVOKE.search(entries[i].body)
            or (
                i != last.index
                and not SKIP.search(entries[i].body)
                and terms(question) & terms(entries[i].body)
                and not mentioned(value(entries, last), entries[i].body)
            )
        )
        for i in related
    ):
        return None
    a, b = tidy(entries[last.index].body, last.start, last.end)
    last = Link(last.index, a, b)
    if not key(value(entries, last)):
        return None
    return Answer(value(entries, last), (first, last))
