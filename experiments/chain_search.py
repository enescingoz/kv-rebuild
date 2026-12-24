"""Find the current subject in one long history and reopen both supporting quotes."""

import re
from dataclasses import dataclass

from bridge_reader import SKIP, Answer, Link, key, latest, mentioned, read, value
from current_link import REVOKE, tidy
from elapsed_time import terms
from turn_archive import SourceQuote
from turn_calendar import timestamp

PERSONAL = re.compile(r"\b(?:my|our|I|we|me|us)\b", re.IGNORECASE)
MARKED = re.compile(
    r"""["“‘`]([^"”’`\n]{1,80})["”’`]|\b(?:named|called|nicknamed|as|alias|username|handle|name)\s+(?:is\s+)?([\w@.-]+)\b""",
    re.IGNORECASE,
)
TOKEN = r"(?:[A-Z][\w'-]*|[\w-]*\d[\w-]*|[@#][\w-]+)"
LABEL = re.compile(rf"(?<![\w-]){TOKEN}(?:(?: &? ?| and ){TOKEN})*")
INTRO = re.compile(
    r"^(?:(?:A|An|I|My|We|The|Our|Now|Today|On|From|Since|This|For|At|In|As|Earlier|Currently|Last|Update|Correction|Yesterday|It|After|Before|During|When|By|Every|Each|Next)\b[ ,:]*)+"
)
ALIAS = re.compile(
    r"\b(?:is|with|at|by|from|for|to|of|use|joined|hired)\s+([\w-]+)[.!]?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Response:
    outcome: str
    answer: str
    citations: tuple[SourceQuote, ...]
    candidates: tuple[int, ...]


def labels(body):
    for m in MARKED.finditer(body):
        k = 1 if m[1] else 2
        if key(m[k]) not in ("a", "an", "the", "of", "my", "our", "is"):
            yield *m.span(k), 2
            return
    found = False
    for m in LABEL.finditer(body):
        text = INTRO.sub("", m[0])
        if m.start() > 0 and m[0].startswith("The ") and len(text.split()) > 1:
            text = m[0]
        if len(text) < 2 or PERSONAL.fullmatch(text) or text.isnumeric():
            continue
        found = True
        yield m.end() - len(text), m.end(), 2
    if not found:
        m = ALIAS.search(body)
        if m:
            yield *m.span(1), 1


def subject(entries, question):
    focus = terms(question)
    options = []
    for i, e in enumerate(entries):
        body = e.body
        if (
            not PERSONAL.search(body)
            or "?" in body
            or SKIP.search(body)
            or REVOKE.search(body)
        ):
            continue
        for a, b, confidence in labels(body):
            if mentioned(body[a:b], question):
                continue
            topic = terms(body[:a] + " " + body[b:]) - {
                "use",
                "have",
                "play",
                "get",
                "now",
                "current",
                "meet",
                "take",
                "one",
                "also",
                "favorite",
                "name",
            }
            shared = topic & focus
            if shared:
                options.append((len(shared), confidence, i, topic, Link(i, a, b)))
    if not options:
        return None
    # First rank a relation, then use time to resolve other assertions of it.
    anchor = max(options, key=lambda x: (x[0] * x[1], x[1], -x[2]))
    pool = [
        p
        for overlap, conf, _, topic, p in options
        if conf >= anchor[1] and topic & anchor[3] & focus
    ]
    first = latest(entries, pool)
    if not first:
        return None
    when = timestamp(entries[first.index].stamp)
    for e in entries:
        if (
            timestamp(e.stamp) >= when
            and REVOKE.search(e.body)
            and "?" not in e.body
            and (
                mentioned(value(entries, first), e.body)
                or terms(e.body) & anchor[3] & focus
            )
        ):
            return None
    return first


def seek(timeline, reader, question, now, limit=24):
    rows = [i for i, _ in timeline.search(question, now, limit)]
    records = [timeline.entry(i, now) for i in rows]
    first = subject(records, question)

    return property_of(timeline, reader, question, now, rows, records, first, limit)


def property_of(timeline, reader, question, now, rows, records, first, limit):
    """Reopen any selected entity on the same authorized timeline."""

    def reject(outcome):
        return Response(outcome, "", (), tuple(rows))

    if first is None:
        return reject("no_subject")
    entity = value(records, first)
    for i, _ in timeline.search(entity, now, limit):
        if i not in rows:
            rows.append(i)
            records.append(timeline.entry(i, now))
    linked = [
        i
        for i, e in enumerate(records)
        if i != first.index and mentioned(entity, e.body) and "?" not in e.body
    ]
    usable = [
        i
        for i in linked
        if not SKIP.search(records[i].body) and not REVOKE.search(records[i].body)
    ]
    if not usable:
        return reject("no_property")
    query = f"{question.rstrip('?')} ({entity})?"
    last = read(reader, records, usable, query, True, exclude=entity)
    if not last:
        return reject("no_quote")
    for i in linked:
        if timestamp(records[i].stamp) >= timestamp(
            records[last.index].stamp
        ) and REVOKE.search(records[i].body):
            return reject("withdrawn")
    a, b = tidy(records[last.index].body, last.start, last.end)
    last = Link(last.index, a, b)
    prediction = Answer(value(records, last), (first, last))
    citations = tuple(
        timeline.cite(rows[p.index], now, p.start, p.end) for p in prediction.support
    )
    if any(
        c.text != value(records, p)
        for c, p in zip(citations, prediction.support, strict=True)
    ):
        raise ValueError("Recovered source changed")
    return Response("answered", prediction.text, citations, tuple(rows))
