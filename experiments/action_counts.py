"""Count completed first-person actions with an explicit time scope and source spans."""

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta

from amount_memory import NUM, singular
from elapsed_time import STAMP, UNITS, month_shift, terms
from operands import NUMBER, Decision, Similarity, clauses, execute, shortlist
from turn_calendar import CONFLICT, MARKER, timestamp

QUESTION = re.compile(
    r"^how many (.+?) (did|have) (i|we) (?:already )?([a-z]+)\b(.*)$", re.IGNORECASE
)
OWNER = re.compile(
    r"^(?:(?:then|finally|later|also|earlier|again|on|this morning|this afternoon|tonight|the same day|today|first|next)[ ,]+)*(i|we)(?:['’]ve| have)?(?: also| just| already| recently| finally| personally| successfully| actually| even)*\s+([a-z]+)\b(.*)",
    re.IGNORECASE,
)
UNSURE = re.compile(
    r"\b(?:maybe|either|unsure|lost count|cannot|can't|unclear|not sure|not certain|not remember|forgot|forget|already included|could have|may have|might have|not know|some more|a few|several|roughly|approximately|about|perhaps|at least|at most|somewhere|more than|less than|besides|each|failed to)\b",
    re.IGNORECASE,
)
BREAK = re.compile(
    r"\b(?:after|before|in|at|on|over|during|since|to|last|from|this|yesterday|today|tonight|again|with|for|by|as|along|near|and|but|then|while|just)\b|[,;.!?]",
    re.IGNORECASE,
)
LIMIT = re.compile(
    r"\b(?:this|last|previous|next) (week|month|year)\b|\b(?:in|during|for) ("
    + "|".join(calendar.month_name[1:])
    + r")(?: (\d{4}))?\b",
    re.IGNORECASE,
)
TOTAL = re.compile(
    r"\b(?:in total|altogether|so far|overall|all told|in all|up to now|to date|in the past)\b",
    re.IGNORECASE,
)
QUAL = re.compile(r"\b(?:distinct|unique|different|separate|total)\b")
COUNT = re.compile(
    rf"^(?:another |an additional |a further |exactly )?({NUM})\s+(?:(?:additional|more|extra|new|further)\s+)?(.+)",
    re.IGNORECASE,
)
TIME = re.compile(
    r"\b(?:today|yesterday|last|since|next|this|past|during|before|until|between|per|by|ever|from|earlier|more than|total of|left|other than|besides)\b"
)
IRREGULAR = {
    "went": "go",
    "gone": "go",
    "gave": "give",
    "given": "give",
    "bought": "buy",
    "took": "take",
    "taken": "take",
    "made": "make",
    "ran": "run",
    "run": "run",
    "rode": "ride",
    "ridden": "ride",
    "ate": "eat",
    "eaten": "eat",
    "swam": "swim",
    "swum": "swim",
    "wrote": "write",
    "written": "write",
    "read": "read",
    "paid": "pay",
    "built": "build",
    "drew": "draw",
    "drawn": "draw",
    "met": "meet",
    "sold": "sell",
    "flew": "fly",
    "flown": "fly",
    "cut": "cut",
    "won": "win",
    "saw": "see",
    "seen": "see",
    "brought": "bring",
    "drove": "drive",
    "driven": "drive",
    "spent": "spend",
    "sent": "send",
    "got": "get",
    "gotten": "get",
    "had": "have",
    "left": "leave",
    "put": "put",
    "did": "do",
    "done": "do",
    "lost": "lose",
    "found": "find",
    "caught": "catch",
    "sang": "sing",
    "sung": "sing",
    "grew": "grow",
    "grown": "grow",
    "kept": "keep",
    "heard": "hear",
    "taught": "teach",
    "became": "become",
    "baked": "bake",
}
EXCLUDE = {
    "want",
    "need",
    "expect",
    "have",
    "consider",
    "think",
    "try",
    "hope",
    "plan",
    "see",
    "know",
    "remember",
    "believe",
    "hear",
    "intend",
    "get",
    "own",
}


def past(verb):
    if verb in IRREGULAR:
        return {IRREGULAR[verb]}
    if not verb.endswith("ed"):
        return set()
    stem = verb[:-2]
    options = {stem, stem + "e"}
    if stem.endswith("i"):
        options.add(stem[:-1] + "y")
    if len(stem) >= 2 and stem[-1] == stem[-2]:
        options.add(stem[:-1])
    return options


def window(text, today):
    matches = list(LIMIT.finditer(text))
    if not matches:
        return text, None, today
    if len(matches) > 1:
        return None
    m = matches[0]
    clean = (text[: m.start()] + " " + text[m.end() :]).strip()
    if m[2]:
        month = list(calendar.month_name).index(m[2].title())
        year = int(m[3]) if m[3] else today.year - int(month > today.month)
        start = today.replace(year=year, month=month, day=1)
        end = month_shift(start, 1) - timedelta(days=1)
    else:
        shift = 0 if m[0].startswith("this") else -1
        if m[0].startswith("next"):
            return None
        if m[1] == "week":
            start = today - timedelta(days=today.weekday() - 7 * shift)
            end = start + timedelta(days=6)
        else:
            span = 1 if m[1] == "month" else 12
            start = month_shift(
                today.replace(day=1, month=today.month if span == 1 else 1),
                shift * span,
            )
            end = month_shift(start, span) - timedelta(days=1)
    return clean, start, min(end, today)


def nouns(text):
    return tuple(
        singular(w)
        for w in re.findall(r"[a-z]+", text.casefold())
        if w not in ("a", "an", "the", "my", "our", "of")
    )


@dataclass(frozen=True)
class Plan:
    operator: str
    actor: str
    action: str
    obj: tuple[str, ...]
    unit: str
    start: date | None
    stop: date


def plan(question, now):
    q = TOTAL.sub(" ", question.strip().casefold().rstrip("?.!"))
    try:
        period = window(" ".join(q.split()), timestamp(now).date())
    except (OverflowError, ValueError):
        return None
    if not period:
        return None
    query, lo, hi = period
    m = QUESTION.fullmatch(" ".join(query.split()))
    if not m or TIME.search(query):
        return None
    noun, tense, actor, verb, tail = m.groups()
    if tense == "have":
        options = past(verb)
        if not options:
            return None
        verb = min(options, key=len)
    if verb in EXCLUDE:
        return None
    distinct = bool(re.search(r"\b(?:distinct|unique|different|separate)\b", noun))
    subject = QUAL.sub(" ", noun).strip()
    if subject in ("time", "times", "occasion", "occasions"):
        if not tail.strip():
            return None
        obj = nouns(tail)
        operator = "events"
    else:
        if tail.strip() and tail.strip() not in (
            "in",
            "on",
            "at",
            "to",
            "with",
            "for",
            "out",
            "up",
        ):
            return None
        obj = nouns(subject)
        operator = "distinct" if distinct else "sum"
    if not obj:
        return None
    return Plan(
        operator, actor, verb, obj, subject.split(" of ")[0].split()[-1], lo, hi
    )


def contains(seq, part):
    return any(seq[j : j + len(part)] == part for j in range(len(seq) - len(part) + 1))


def count(question, now, turns, taxonomy=None):
    spec = plan(question, now)
    if spec is None:
        return None
    items = {}
    sources = []
    values = []
    for c in clauses(turns, now):
        day = c.day or timestamp(c.timestamp).date()
        if day > spec.stop or (spec.start is not None and day < spec.start):
            continue
        plain = STAMP.sub(" ", c.text).casefold().strip(" .,")
        if UNSURE.search(plain) or CONFLICT.search(plain):
            if set(nouns(plain)) & set(spec.obj) or any(
                spec.action in past(v) for v in re.findall(r"[a-z]+", plain)
            ):
                return None
            continue
        m = OWNER.match(plain)
        if not m or m[1] != spec.actor or spec.action not in past(m[2]):
            continue
        body = m[3].strip(" .,")
        if re.search(
            r"\b(?:never|not|no|didn['’]t|if|instead|almost|except|only if|will)\b",
            body,
        ):
            continue
        if spec.operator == "events":
            if not contains(nouns(body), spec.obj):
                continue
            if re.search(r"\b(?:twice|times|every|each|daily)\b", body):
                return None
            marker = day
            value = 1
        elif spec.operator == "distinct":
            body = re.sub(r"^(?:in|on|to|at|with|from)\s+", "", body)
            obj = BREAK.split(body, 1)[0]
            marker = nouns(obj)
            if (
                not marker
                or marker == spec.obj
                or len(marker) > 5
                or any(
                    x in marker
                    for x in ("some", "many", "several", "another", "it", "one", "that")
                )
            ):
                return None
            if not contains(marker, spec.obj):
                if taxonomy is None:
                    return None
                member = taxonomy.member(marker, spec.obj)
                if member is None:
                    return None
                if not member:
                    continue
            value = 1
        else:
            quantity = COUNT.match(body)
            if not quantity:
                if contains(nouns(body), spec.obj):
                    return None
                continue
            target = nouns(quantity[2])
            if target[: len(spec.obj)] != spec.obj:
                continue
            if TOTAL.search(body) or re.search(
                r"\b(?:and|plus|times|each|per|or)\b", body
            ):
                return None
            value = int(quantity[1]) if quantity[1].isdigit() else NUMBER[quantity[1]]
            marker = (day, value)
        if marker in items:
            if spec.operator != "distinct" and c.text != items[marker].text:
                return None
            continue
        items[marker] = c
        values.append(value)
        sources.append(c)
    if not sources:
        return None
    return Decision(sum(values), spec.unit, tuple(sources), tuple(map(str, values)))


def calculate(q, now, turns, model=None, taxonomy=None, *, scoped=False):
    if not UNITS.match(q):
        return count(q, now, turns, taxonomy)
    dated = [
        t
        for t in turns
        if t.role == "user"
        and timestamp(t.date) <= timestamp(now)
        and not any(MARKER.match(line) for line in t.text.splitlines())
    ]
    if scoped:
        rows = [c for c in shortlist(dated, q, now) if not CONFLICT.search(c.text)]
        decision = execute(q, now, rows, Similarity(model))
        if not decision:
            return None
        # Reconsider evidence only for the subject and action of a selected
        # statement. Common words and unrelated hedges may not cancel it.
        for source in decision.sources:
            focus = terms(q) & terms(STAMP.sub(" ", source.text))
            for turn in dated:
                if timestamp(turn.date) < timestamp(source.timestamp):
                    continue
                for clause in re.split(r"[?!;.]|\n", turn.text):
                    if not (CONFLICT.search(clause) or UNSURE.search(clause)):
                        continue
                    overlap = focus & terms(clause)
                    if len(overlap) >= 2 or any(len(w) >= 5 for w in overlap):
                        return None
                    if (
                        turn.session == source.session
                        and turn.turn == source.turn
                        and CONFLICT.search(clause)
                    ):
                        return None
        return decision
    for t in dated:
        if (UNSURE.search(t.text) or CONFLICT.search(t.text)) and set(nouns(q)) & set(
            nouns(t.text)
        ):
            return None
    return execute(q, now, shortlist(dated, q, now), Similarity(model))
