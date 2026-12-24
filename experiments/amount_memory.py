"""Evidence-backed counts from time-scoped, first-person statements.

Use only in a single authorized history. The caller supplies all session metadata
and the original turn boundaries. Unknown is a normal result.
"""

import re
from dataclasses import dataclass
from unicodedata import normalize

from dated_evidence import token_span
from turn_calendar import MARKER, timestamp, verified

WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]
NUM = r"(?:[0-9]{1,7}|" + "|".join(WORDS) + r"|an?)"
SCREEN = re.compile(
    r"\bhow many\b(?! (?:days?|weeks?|months?|years?)\b)", re.IGNORECASE
)
ACTIONS = {
    "buy": "buy bought purchased purchase",
    "get": "get got gotten",
    "read": "read",
    "finish": "finish finished complete completed",
    "make": "made make",
    "build": "built build",
    "catch": "catch caught",
    "take": "take took taken",
    "write": "write wrote written",
    "give": "gave give given",
    "find": "find found",
    "sell": "sell sold",
    "lose": "lost lose",
    "spend": "spend spent",
    "have": "have own had owned keep hold possess",
}
VERBS = {v: k for k, group in ACTIONS.items() for v in group.split()}
ADD = {
    "buy",
    "get",
    "receive",
    "add",
    "adopt",
    "acquire",
    "collect",
    "gain",
    "earn",
    "find",
}
REMOVE = {"sell", "lose", "use", "donate", "return", "give", "discard", "remove"}
for root in (
    ADD
    | REMOVE
    | {
        "visit",
        "attend",
        "watch",
        "pick",
        "cook",
        "bake",
        "deliver",
        "ship",
        "mail",
        "send",
        "print",
        "knit",
        "sew",
        "pack",
        "try",
        "paint",
        "plant",
        "repair",
        "save",
        "run",
        "walk",
        "play",
        "rent",
        "order",
        "borrow",
        "lend",
        "replace",
        "train",
        "post",
    }
):
    if root in VERBS:
        continue
    irregular = {
        "send": "sent",
        "lend": "lent",
        "run": "ran",
        "sew": "sewed",
        "try": "tried",
        "ship": "shipped",
        "knit": "knitted",
    }
    past = irregular.get(root, root + ("d" if root.endswith("e") else "ed"))
    VERBS[root] = VERBS[past] = root
VERBS["won"] = "win"
PAST = "|".join(
    sorted(
        (v for v, k in VERBS.items() if v != k or k in ("have", "read", "knit")),
        key=lambda v: (-len(v), v),
    )
)
ASSERTION = re.compile(
    rf"\bi (?:have |had )?(?:(?:also|just|now|currently|already|recently|actually|only|still|finally|exactly) )*"
    rf"({PAST}) (?:(?:exactly|only|another|an additional|a total of|now|just|up to) )*"
    rf"({NUM}) ((?:[a-z-]+ *){{1,7}})"
)
TOTAL = re.compile(
    r"\b(?:a total of|in total|all told|so far|altogether|overall|in all|grand total)\b"
)
DATED = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* \d{1,2}\b|\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"
)
EXCLUDE = re.compile(
    r"\b(?:if|would|should|might|could|plan|hope|want|will|maybe|about|roughly|around|almost|either|between|never|approximately|estimate)\b"
)
REVISE = re.compile(
    r"\b(?:actually|correct(?:ion|ing|ed)?|mistake|meant|wrong|miscounted|instead|rather)\b"
)
NEGATIVE = re.compile(r"\b(?:not|didn't|don't|no longer|haven't|isn't|wasn't)\b")


@dataclass(frozen=True)
class Fact:
    session: int
    turn: int
    offset: int
    quote: str
    action: str
    number: int
    revision: bool
    more: bool
    summary: bool = False


@dataclass(frozen=True)
class Result:
    value: int | None
    status: str
    sources: tuple[Fact, ...] = ()


def singular(noun):
    if noun.endswith("ies"):
        return noun[:-3] + "y"
    if noun.endswith(("xes", "ches", "shes", "sses")):
        return noun[:-2]
    return noun[:-1] if noun.endswith("s") and not noun.endswith("ss") else noun


def parse(question):
    q = question.strip().casefold().rstrip("?.!")
    q = re.sub(
        r"\b(?:in total|altogether|so far|right now|as of now|currently|now|still|total|overall|left)\b",
        " ",
        q,
    )
    q = " ".join(q.split())
    scope = ""
    place = re.search(r" (?:in|on|at) (?:my |the )?[a-z-]+(?: [a-z-]+)?$", q)
    if place:
        scope = place[0].strip()
        if re.search(r"\b(?:past|last|this|first|each|all|year|month|week)\b", scope):
            return None
        q = q[: place.start()]
    match = re.fullmatch(
        r"how many ([a-z-]+(?: [a-z-]+){0,2}) (?:do|did|have) i ([a-z]+)", q
    )
    if not match or match[2] not in VERBS:
        return None
    nouns = match[1].split()
    if any(
        w
        in {
            "different",
            "distinct",
            "more",
            "fewer",
            "other",
            "extra",
            "new",
            "additional",
            "of",
        }
        for w in nouns
    ):
        return None
    if match[2] in {"have", "own", "hold", "keep", "possess"} and "do i " not in q:
        return None
    return VERBS[match[2]], (*nouns[:-1], singular(nouns[-1])), scope


def extract(body, obj, session, turn, scope):
    text = normalize("NFC", body)
    if any(MARKER.match(line) for line in text.splitlines()):
        return
    unresolved = re.search(
        r"\b(?:i forget (?:if|whether)|not sure (?:if|whether)|uncertain whether|"
        r"might (?:overlap|include|be part)|possibly (?:overlap|included)|"
        r"may (?:have )?(?:overlap|include|counted)|double[- ]count(?:ed|ing)?)\b",
        text.casefold(),
    )
    for sentence in re.finditer(r"[^.!?\n]+[.!?]?", text):
        quote = sentence[0].strip()
        line = quote.casefold().replace("’", "'").replace("i've", "i have")
        words = re.findall(r"[a-z-]+", line)
        if obj[-1] not in {singular(w) for w in words}:
            continue
        if scope and not re.search(r"\b" + re.escape(scope) + r"\b", line):
            continue
        if unresolved:
            yield Fact(
                session, turn, sentence.start(), quote, "uncertain", 0, False, False
            )
            return
        revision = bool(REVISE.search(line))
        if "?" in line or re.search(
            r"\b(?:will|plan|hope|want|would|might|if|should)\b", line
        ):
            continue
        if re.search(r"[\"“”]|\b(?:said|told|claimed|wrote) (?:that )?i\b", line):
            continue
        matches = (
            []
            if EXCLUDE.search(line) or "up to " in line
            else list(ASSERTION.finditer(line))
        )
        found = False
        for m in matches:
            tail = m[3].split()
            more = (
                tail[0] in {"extra", "additional", "more"}
                or "another " in m[0]
                or "additional " in m[0]
            )
            if tail[0] in {"additional", "extra", "more"}:
                tail = tail[1:]
            if (
                len(tail) < len(obj)
                or (*tail[: len(obj) - 1], singular(tail[len(obj) - 1])) != obj
            ):
                continue
            number = (
                int(m[2])
                if m[2].isdigit()
                else WORDS.index(m[2])
                if m[2] in WORDS
                else 1
            )
            action = VERBS[m[1]]
            if NEGATIVE.search(line[: m.end(2)]) or re.search(
                r"\b(?:or|each|per|every|same)\b", line
            ):
                continue
            if len(matches) > 1 or re.search(rf"\b(?:and|plus) {NUM}\b", line):
                continue
            found = True
            yield Fact(
                session,
                turn,
                sentence.start() + len(sentence[0]) - len(sentence[0].lstrip()),
                quote,
                action,
                number,
                revision,
                more,
                bool(TOTAL.search(line)),
            )
        if not found and (
            revision
            or re.search(
                r"\b(?:some|several|few|many|more|uncertain|unsure|unknown)\b", line
            )
            and re.search(r"\bi\b", line)
            or NEGATIVE.search(line)
            or (re.search(r"\bi\b", line) and re.search(rf"\b{NUM}\b", line))
        ):
            yield Fact(
                session, turn, sentence.start(), quote, "uncertain", 0, False, False
            )


def candidates(question, now, dates, sessions):
    request = parse(question)
    if not request:
        return None, []
    action, obj, scope = request
    cutoff = timestamp(now)
    facts = []
    for i, (date, messages) in enumerate(zip(dates, sessions, strict=True)):
        if timestamp(date) > cutoff:
            continue
        for j, m in enumerate(messages):
            if m["role"] == "user":
                facts.extend(extract(m["content"], obj, i, j, scope))
            elif m["role"] != "assistant":
                raise ValueError("Unknown role")
    return action, sorted(
        facts,
        key=lambda f: (
            dates[f.session][:10],
            dates[f.session][-5:],
            f.session,
            f.turn,
            f.offset,
        ),
    )


def resolve(action, facts, dates):
    if not action:
        return Result(None, "unsupported")
    if action == "have":
        # Absolute observations reset the balance. Only deltas after the last
        # complete snapshot affect current inventory.
        starts = [i for i, f in enumerate(facts) if f.action == "have" and not f.more]
        if not starts:
            return Result(None, "no baseline")
        start = starts[-1]
        if any(
            dates[f.session] == dates[facts[start].session]
            and f.session != facts[start].session
            for f in facts[:start]
        ):
            return Result(None, "tie")
        facts = facts[start:]
    else:
        facts = [f for f in facts if f.action in (action, "uncertain")]
    if not facts:
        return Result(None, "no evidence")
    used = []
    total = 0
    for f in facts:
        if f.action == "uncertain":
            return Result(None, "ambiguous")
        if (
            used
            and dates[used[-1].session] == dates[f.session]
            and used[-1].session != f.session
        ):
            return Result(None, "tie")
        if action == "have":
            if f.action not in (ADD | REMOVE | {"have"}) or (f.revision and used):
                return Result(None, "unclear change")
            sign = -1 if f.action in REMOVE else 1
        else:
            sign = 1
            if f.summary:
                if total != f.number and used and not f.revision:
                    return Result(None, "conflicting total")
                total = 0
            elif f.revision:
                if len(used) != 1:
                    return Result(None, "unclear correction")
                total = 0
        if any(g.quote.casefold() == f.quote.casefold() for g in used):
            if DATED.search(f.quote.casefold()):
                continue
            return Result(None, "possible duplicate")
        total += sign * f.number
        if total < 0:
            return Result(None, "negative balance")
        used.append(f)
    return Result(total, "answered", tuple(used))


def cite(result, tape, tok, bounds, dates, sessions, current):
    """Validate every contributing date and quote using the archived IDs."""
    chosen = sorted({f.session for f in result.sources})
    if not chosen:
        return []
    spans = [bounds[i] for i in chosen]
    docs, turns = verified(
        tape,
        tok,
        spans,
        [dates[i] for i in chosen],
        [sessions[i] for i in chosen],
        current,
    )
    lookup = {(chosen[t.session], t.number): t for t in turns}
    citations = []
    for f in result.sources:
        t = lookup[(f.session, f.turn)]
        i = t.session
        doc = docs[i]
        start = t.char + f.offset
        if doc[start : start + len(f.quote)] != f.quote:
            raise ValueError("Incorrect quote")
        q = token_span(tape, tok, spans[i], doc, start, f.quote)
        stamp = token_span(tape, tok, spans[i], doc, 0, t.stamp)
        if not stamp or not q:
            raise ValueError("Unrecoverable quote or date")
        citations.append((f.session, stamp, q))
    return citations
