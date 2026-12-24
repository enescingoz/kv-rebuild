"""Compute durations from structured user turns in one authorized history.

The caller must keep authoritative roles, ordering and dates at ingestion.
Plain text cannot distinguish typed speaker markers from actual turns.
"""

import re
from dataclasses import dataclass
from datetime import datetime
from unicodedata import normalize

from dated_evidence import token_span
from elapsed_time import HEADER, STAMP, VERBS, answer, endpoints, terms

CONFLICT = re.compile(
    r"\b(?:correction|mistaken|never|didn['’]t|did not|no longer|cancelled|canceled|wrong date|incorrect)\b",
    re.IGNORECASE,
)
MARKER = re.compile(
    r"^\s*(?:(?:user|assistant|system):|\d{4}/\d\d/\d\d \(\w{3}\) \d\d:\d\d)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Turn:
    session: int
    number: int
    stamp: str
    body: str
    char: int


@dataclass(frozen=True)
class Citation:
    session: int
    turn: int
    date: str
    header: tuple[int, int]
    span: tuple[int, int]
    chars: tuple[int, int]
    quote: str


def timestamp(stamp):
    if not HEADER.fullmatch(stamp) or stamp != stamp.strip():
        raise ValueError("Expected a timestamp with minute precision")
    return datetime.strptime(stamp[:10] + stamp[-6:], "%Y/%m/%d %H:%M")


def verified(tape, tok, bounds, dates, sessions, current):
    now = timestamp(current)
    previous = 0
    docs, turns = {}, []
    for i, (span, stamp, messages) in enumerate(
        zip(bounds, dates, sessions, strict=True)
    ):
        lo, hi = span
        if not previous <= lo < hi <= tape.size:
            raise ValueError("Overlapping or invalid session ranges")
        previous = hi
        if timestamp(stamp) > now:
            continue
        lines = [stamp + "\n"]
        cursor = len(lines[0])
        for number, m in enumerate(messages):
            role, body = m["role"], normalize("NFC", m["content"])
            if role not in ("user", "assistant"):
                raise ValueError("Unknown role")
            if role == "user":
                turns.append(Turn(i, number, stamp, body, cursor + len(role) + 2))
            lines.append(f"{role}: {body}\n")
            cursor += len(lines[-1])
        doc = "".join(lines)
        if tok.decode(tape.read(lo, hi).tolist(), skip_special_tokens=False) != doc:
            raise ValueError("Turn metadata does not reproduce the archive")
        docs[i] = doc
    return docs, turns


def evidence(turns):
    lines, anchors = [], {}
    cursor = 0
    for turn in turns:
        parts = turn.body.splitlines()
        if any(MARKER.match(line) for line in parts):
            continue
        # Give each turn one genuine header. Keep one character per line break
        # so that selected offsets also address the exact original occurrence.
        flat = re.sub(r"[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]", " ", turn.body)
        head = turn.stamp + "\nUser: "
        anchors[cursor] = (turn, cursor + len(head))
        lines.append(head + flat + "\n")
        cursor += len(lines[-1])
    return "".join(lines), anchors


def directional(question, dates):
    if len(dates) != 2:
        return True
    q = question.casefold()
    if " between " in q:
        return True
    if re.match(r"^how many (?:days|weeks|months) before ", q) or " after " in q:
        # endpoints() returns the reference event first for "before A did I B"
        # and the later event first for "B after A".
        return dates[0] > dates[1]
    return False


def conflict(description, selected, turns):
    words = terms(description)
    since = timestamp(selected.stamp)
    for other in turns:
        when = timestamp(other.stamp)
        if when < since or (
            when == since
            and other.session == selected.session
            and other.number < selected.number
        ):
            continue
        for part in re.split(r"[.!?\n]", other.body):
            if CONFLICT.search(part):
                hit = terms(part) & words
                if len(hit) >= 2 or any(len(w) >= 5 for w in hit):
                    return True
    return False


PERSONAL = re.compile(r"\b(?:i|we|my|our)\b", re.IGNORECASE)
SUBJECT = re.compile(r"\b(?:i|we)\b", re.IGNORECASE)
INDIRECT = re.compile(
    r"\b(?:heard|hear|told|said|says?|asked|read that|noticed|learned|"
    r"found out|think|thought|wonder|wondered|suspect|believe|dreamt|dreamed|"
    r"reported|mentioned|wrote|quoted|texted|helped|let|made|had someone|"
    r"remember(?:ed)? (?:when|that)|someone|somebody)\b",
    re.IGNORECASE,
)
NON_EVENT = re.compile(
    r"\b(?:want|plan|hope|intend|expect|would like|going|meant|wanted|planned|tried) to\b"
    r"|\b(?:example|imagine|hypothetically|could|should|may|might|unless|almost)\b",
    re.IGNORECASE,
)


CLAUSE = re.compile(
    r"[;:,]|\b(?:but|while|when|because|whereas)\b|"
    r"\band\s+(?=(?:I|i|we|my|our|his|her|their|they|she|he|a|an|the)\b|[A-Z][a-z]+\s+\w+)",
)
THIRD = re.compile(r"\b(?:he|she|they|someone|somebody)\b", re.IGNORECASE)


def eligible_event(desc, event, anchors):
    """Check the subject of each candidate before resolving competing dates."""
    turn, start = anchors[event.anchor]
    left, right = max(0, event.start - start), event.end - start
    if not 0 <= left < right <= len(turn.body):
        raise ValueError("Event outside original turn")
    begin = max(turn.body.rfind(c, 0, left) for c in ".?!") + 1
    sentence = re.match(r"[^.?!]*[.?!]?", turn.body[begin:])[0]
    if sentence.endswith("?") or NON_EVENT.search(STAMP.sub(" ", sentence)):
        return False
    if not PERSONAL.search(desc):
        return True
    quote = turn.body[left:right]
    if not SUBJECT.search(quote) or re.search(r'["“”‘]', sentence):
        return False
    if INDIRECT.search(sentence) or re.search(
        r"\b(?:according to|as (?:an? )?example)\b", sentence, re.IGNORECASE
    ):
        return False
    # Match the topic and the subject together. A second clause may mention
    # a similar event involving somebody else on the same day.
    wanted = terms(desc)
    actions = wanted & set(VERBS.values())
    hit = wanted & event.words
    # events() clips each candidate between the adjacent dates. Bind this
    # particular date to its own clause, allowing "Yesterday, I ..." as well.
    if len(list(STAMP.finditer(quote))) != 1 or "@" in quote:
        return False
    timed = STAMP.sub(" @ ", quote)
    timed = re.sub(r"^([ ]*(?:on )?@)\s*,\s*", r"\1 ", timed, flags=re.IGNORECASE)
    timed = re.sub(r",\s*(?:on )?@\s*$", " @", timed, flags=re.IGNORECASE)
    for clause in CLAUSE.split(timed):
        if "@" not in clause:
            continue
        owner = SUBJECT.search(clause)
        if not owner:
            continue
        tail = clause[owner.end() :]
        local = terms(tail)
        if THIRD.search(tail) or not hit <= local:
            continue
        if re.search(
            r"\b(?:wish|wished|hope|dream|imagine|think)\b", tail, re.IGNORECASE
        ):
            continue
        # Watching someone perform an action differs from performing it.
        if re.search(r"\b(?:saw|watched)\b", tail, re.IGNORECASE) and not actions & {
            "see",
            "watch",
        }:
            continue
        return True
    return False


def ask(tape, tok, bounds, dates, sessions, question, current):
    """Scan explicit events in the permitted history and return cited spans or None."""
    spec = endpoints(question)
    if not spec:
        return None
    docs, turns = verified(tape, tok, bounds, dates, sessions, current)
    text, anchors = evidence(turns)
    result = answer(
        question,
        current,
        text,
        eligible=lambda desc, event: eligible_event(desc, event, anchors),
    )
    if not result or not directional(question, [e["date"] for e in result["events"]]):
        return None
    sources = []
    for desc, event in zip(spec[1], result["events"], strict=True):
        turn, start = anchors[event["header"]]
        if conflict(desc, turn, turns):
            return None
        left = max(0, event["start"] - start)
        right = event["end"] - start
        if not 0 <= left < right <= len(turn.body):
            raise ValueError("Event outside original turn")
        fragment = turn.body[left:right]
        quote = fragment.strip()
        if not quote:
            return None
        left += len(fragment) - len(fragment.lstrip())
        session = turn.session
        doc = docs[session]
        pos = turn.char + left
        if doc[pos : pos + len(quote)] != quote:
            raise ValueError("Incorrect occurrence")
        span = token_span(tape, tok, bounds[session], doc, pos, quote)
        header = token_span(tape, tok, bounds[session], doc, 0, turn.stamp)
        if not span or not header:
            return None
        sources.append(
            Citation(
                session,
                turn.number,
                event["date"],
                header,
                span,
                (left, left + len(quote)),
                quote,
            )
        )
    return result["text"], sources
