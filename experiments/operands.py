"""Select dated statements, then compute a duration or count with cited operands."""

import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from amount_memory import NUM, SCREEN, VERBS, WORDS, singular
from contrast_memory import concepts
from elapsed_time import STAMP, UNITS, endpoints, month_shift, resolve
from turn_calendar import (
    CONFLICT,
    INDIRECT,
    MARKER,
    NON_EVENT,
    SUBJECT,
    THIRD,
    timestamp,
)

NEG = re.compile(
    r"\b(?:never|not|didn't|couldn't|no longer|will|should|may|if|might|can|would|hope|planning|plan|expect|about|roughly|almost|nearly|want|wish|suggest|probably|already counted|same one|planning on)\b",
    re.IGNORECASE,
)
WHEN = re.compile(
    r"\b(?:last|past|next|this|during|within|since|before|after|between|yesterday|today|each|per)\b",
    re.IGNORECASE,
)
AMOUNT = re.compile(rf"(?<![\w.+-])({NUM})(?![\w.]\d)\b", re.IGNORECASE)
NOUN = re.compile(
    r"\bhow many (.+?)\s+(?:did|have|do|had|was|were|are|has|can|would)\b",
    re.IGNORECASE,
)
TIME = re.compile(
    r"\b(?:days?|months?|weeks?|years?|hours?|minutes?|ago)\b", re.IGNORECASE
)
SPLIT = re.compile(r"[^.!?;\n]+(?:[.!?;]|$)")
STOP = {
    "total",
    "altogether",
    "different",
    "distinct",
    "unique",
    "all",
    "overall",
    "more",
    "other",
    "separate",
    "new",
    "various",
    "additional",
    "times",
    "individual",
}
NUMBER = {**dict(zip(WORDS, range(len(WORDS)), strict=True)), "a": 1, "an": 1}
PAST = re.compile(
    r"\b(?:\w+ed|went|saw|took|made|bought|got|ran|swam|ate|read|rode|did|had|sold|built|held|gave|lost|found|sent|spent|wrote|won|kept|caught|drew|grew|flew|taught|began|left|quit|met|paid|chose|cut|been|done|seen|taken|gone|given|written)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Turn:
    session: int
    turn: int
    date: str
    role: str
    text: str


@dataclass(frozen=True)
class Clause:
    session: int
    turn: int
    start: int
    text: str
    day: date | None
    timestamp: str


@dataclass(frozen=True)
class Decision:
    number: int
    unit: str
    sources: tuple[Clause, ...]
    values: tuple[str, ...]


def specification(question):
    if UNITS.match(question):
        parsed = endpoints(question)
        rest = question[UNITS.match(question).end() :].strip().casefold().rstrip("?")
        if not parsed and "since " in rest:
            parsed = (UNITS.match(question)[1].lower(), [rest.split("since ", 1)[1]])
        if not parsed:
            return None
        unit, queries = parsed
        if not all(q.strip() for q in queries):
            return None
        return "duration", unit, queries
    if not SCREEN.search(question) or WHEN.search(question):
        return None
    match = NOUN.search(question)
    if not match or re.search(
        r"\b(?:more than|fewer|less than|left|remain|in common)\b",
        question,
        re.IGNORECASE,
    ):
        return None
    noun = match[1].casefold().strip()
    heads = [word for word in re.findall(r"[a-z]+", noun) if word not in STOP]
    if "times" in noun.split():
        kind, unit = "events", "times"
    elif heads:
        unit = heads[-1]
        kind = (
            "distinct"
            if re.search(r"\b(?:different|distinct|unique)\b", noun)
            else "sum"
        )
    else:
        return None
    return kind, unit, [question]


def clauses(turns, now):
    cutoff = timestamp(now)
    seen = {}
    for r in turns:
        t = timestamp(r.date)
        if r.role not in ("user", "assistant"):
            raise ValueError("Unknown role")
        if r.role != "user" or t > cutoff:
            continue
        k = r.session, r.turn
        if k in seen and seen[k] != r:
            raise ValueError("Inconsistent source")
        seen[k] = r
    for r in sorted(
        seen.values(), key=lambda r: (timestamp(r.date), r.session, r.turn)
    ):
        if any(MARKER.match(line) for line in r.text.splitlines()):
            continue
        for m in SPLIT.finditer(r.text):
            text = m[0].strip()
            if len(text) > 450 or len(text) < 5 or "?" in text:
                continue
            start = m.start() + len(m[0]) - len(m[0].lstrip())
            marks = list(STAMP.finditer(text))
            if len(marks) > 1:
                continue
            day = None
            if marks:
                posted = timestamp(r.date).date()
                try:
                    day = resolve(marks[0][0], posted)
                except (ValueError, KeyError, OverflowError):
                    continue
                if day > posted:
                    continue
            yield Clause(r.session, r.turn, start, text, day, r.date)


def masked(s):
    return " ".join(AMOUNT.sub(" ", STAMP.sub(" ", s)).split())


def words(s):
    s = re.sub(r"\b[a-z]+\b", lambda m: VERBS.get(m[0], m[0]), s.casefold())
    return set(concepts(masked(s))) - set(
        concepts(
            "many times total since different distinct ago altogether also still already last overall currently"
        )
    )


def possible(c):
    text = STAMP.sub(" ", c.text)
    return bool(
        SUBJECT.search(text)
        and PAST.search(text)
        and not (
            THIRD.search(text)
            or INDIRECT.search(text)
            or NEG.search(text)
            or NON_EVENT.search(text)
            or CONFLICT.search(text)
            or re.search(r'["“”]', text)
        )
    )


def shortlist(turns, q, now, limit=24):
    spec = specification(q)
    asks = spec[2] if spec else [q]
    focus = [words(s) for s in asks]
    rows = []
    for c in clauses(turns, now):
        topic = words(c.text)
        overlap = max((len(w & topic) / max(1, len(w)) for w in focus), default=0)
        if overlap and SUBJECT.search(c.text):
            rows.append((overlap, c))
    rows.sort(key=lambda p: -p[0])
    return [c for _, c in rows[:limit]]


class Similarity:
    def __init__(self, encoder=None):
        self.encoder = encoder
        self.vector = lru_cache(maxsize=64)(self._vector)

    def _vector(self, s):
        return self.encoder([masked(s)])[0]

    def score(self, desc, text):
        given, actual = words(desc), words(text)
        shared = given & actual
        lexical = len(shared) / max(1, len(given))
        if self.encoder is None:
            return lexical
        cosine = float(self.vector(desc) @ self.vector(text))
        return 0.35 * lexical + 0.65 * max(0.0, min(1.0, (cosine - 0.48) / 0.42))


def duration(unit, descs, now, pool, engine):
    picked = []
    for desc in descs:
        by_date = {}
        for c in pool:
            if not c.day:
                continue
            strength = engine.score(desc, c.text)
            if c.day not in by_date or strength > by_date[c.day][0]:
                by_date[c.day] = (strength, c)
        ordered = sorted(by_date.values(), key=lambda x: -x[0])
        if (
            not ordered
            or ordered[0][0] < 0.52
            or (len(ordered) > 1 and ordered[0][0] - ordered[1][0] < 0.10)
        ):
            return None
        picked.append(ordered[0][1])
    a, b = sorted(
        [c.day for c in picked] + ([timestamp(now).date()] if len(picked) == 1 else [])
    )
    if a == b and len(picked) > 1:
        return None
    result = (b - a).days
    if unit == "weeks":
        if result % 7:
            return None
        result //= 7
    if unit == "months":
        result = (b.year - a.year) * 12 + b.month - a.month
        if month_shift(a, result) != b:
            return None
    return Decision(result, unit, tuple(picked), (a.isoformat(), b.isoformat()))


def amount(c, unit):
    text = STAMP.sub(" ", c.text).casefold()
    values = []
    for m in AMOUNT.finditer(text):
        tail = re.findall(r"[a-z]+", text[m.end() :])[:4]
        if not tail or TIME.fullmatch(tail[0]):
            continue
        if any(singular(t) == singular(unit) for t in tail):
            values.append(int(m[1]) if m[1].isdigit() else NUMBER[m[1]])
    if len(values) != 1 or re.search(
        r"\b(?:total|altogether|combined|so far|overall|including|each|twice|every|per|both)\b",
        text,
    ):
        return None
    return values[0]


def execute(question, now, rows, engine):
    spec = specification(question)
    if not spec:
        return None
    kind, unit, descs = spec
    if any(timestamp(c.timestamp) > timestamp(now) for c in rows):
        raise ValueError("Future operand")
    if any(
        CONFLICT.search(c.text) and any(words(c.text) & words(s) for s in descs)
        for c in rows
    ):
        return None
    pool = [c for c in rows if possible(c)]
    if kind == "duration":
        return duration(unit, descs, now, pool, engine)
    selected = []
    operands = []
    seen = set()
    for c in pool:
        if engine.score(question, c.text) < 0.52:
            continue
        if kind != "events" and not (words(unit) & words(c.text)):
            continue
        if kind == "sum":
            number = amount(c, unit)
            if number is None:
                return None
            marker = (c.day, masked(c.text).casefold(), number)
        elif kind == "events":
            if not c.day or re.search(
                r"\b(?:twice|times|every|each|again)\b", c.text, re.IGNORECASE
            ):
                return None
            marker = c.day
            number = 1
        else:
            names = re.findall(
                r"\b[A-Z][a-z]{2,}(?: [A-Z][a-z]{2,})*\b", STAMP.sub("", c.text)
            )
            names = [
                n
                for n in names
                if n not in ("The", "This", "Our", "Yesterday", "Today", "Last", "Just")
            ]
            if len(names) != 1:
                return None
            marker = names[0].casefold()
            number = 1
        if marker in seen:
            if kind == "events" and not any(
                x.day == c.day and masked(x.text) == masked(c.text) for x in selected
            ):
                return None
            continue
        seen.add(marker)
        selected.append(c)
        operands.append(number)
    if not selected:
        return None
    return Decision(sum(operands), unit, tuple(selected), tuple(map(str, operands)))
