"""Check copied facts and recompute explicit totals and date differences from user turns.

Works on one authorized history, with trusted authorship and report timestamps.
The selector may miss context. A literal match is necessary for a quote here,
but is not evidence of entailment. Decline if the operation is unsupported.
"""

import re
from dataclasses import dataclass

from contrast_memory import concepts, stem
from elapsed_time import STAMP, UNITS, endpoints, month_shift, resolve
from memory_qa import units
from operands import NEG, NOUN, NUMBER, SPLIT, VERBS
from quantity_plan import QUANTITY
from turn_calendar import CONFLICT, MARKER, NON_EVENT, timestamp

OTHER = re.compile(
    r"\b(?:his|hers|their|she|he|they|someone|somebody)\b|\bmy (?:[a-z]+ )?"
    r"(?:friend|colleague|coworker|partner|neighbor|classmate|brother|sister|parent|mother|father|wife|husband|son|daughter|boss)\b",
    re.IGNORECASE,
)
PERSONAL = re.compile(r"\b(i|my|we|our|me)\b", re.IGNORECASE)
COMBINE = re.compile(
    r"\b(?:across|total|combined|in all|both|overall|together|altogether|sum)\b",
    re.IGNORECASE,
)
EXCLUDE = re.compile(
    r"\b(?:left|minus|except|more than|less than|unique|distinct|different|average|each|per|remaining|difference|before|after|since|last|within)\b",
    re.IGNORECASE,
)
IGNORE = set(
    concepts(
        "day days week weeks month months elapsed passed ago between both date number just only please many combined total together overall all altogether across in went first back time"
    )
)
SPEECH = re.compile(
    r"\b(?:might|maybe|planning|guess|probably|heard|suggest|proposed|estimated|could|should)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Decision:
    operation: str
    text: str
    indices: tuple
    operands: tuple = ()


def keys(text):
    words = re.findall("[a-z]+", STAMP.sub(" ", text).casefold())
    return set(concepts(" ".join(VERBS.get(x, x) for x in words))) - IGNORE


def observations(records, now):
    limit = timestamp(now)
    for i, r in enumerate(records):
        if (
            r["role"] != "user"
            or timestamp(r["date"]) > limit
            or MARKER.search(r["text"])
        ):
            continue
        for match in SPLIT.finditer(r["text"]):
            phrase = match[0].strip()
            if (
                not phrase
                or phrase.endswith("?")
                or SPEECH.search(phrase)
                or NON_EVENT.search(phrase)
                or CONFLICT.search(phrase)
                or NEG.search(STAMP.sub(" ", phrase))
            ):
                continue
            yield i, phrase


def dates(question):
    unit = UNITS.match(question)
    if not unit:
        return None
    parsed = endpoints(question)
    if parsed and len(parsed[1]) == 2:
        return parsed
    span = re.search(r"\bfrom (.+?) (?:to|until) (.+)", question, re.IGNORECASE)
    if span:
        return unit[1].casefold(), span.groups()
    return None


def duration(parsed, records, phrases):
    unit, descriptions = parsed
    parts = [keys(s) for s in descriptions]
    candidates = []
    for i, text in phrases:
        stamps = STAMP.findall(text)
        if len(stamps) != 1 or OTHER.search(text):
            continue
        stamp = timestamp(records[i]["date"]).date()
        try:
            d = resolve(stamps[0], stamp)
        except (ValueError, StopIteration, OverflowError):
            continue
        if d <= stamp:
            candidates.append((i, d, keys(text)))
    selected = []
    for side, needed in enumerate(parts):
        # Use shared subject words from the other endpoint to break ties.
        choices = {}
        ambiguous = set()
        for i, d, words in candidates:
            matched = needed & words
            # Both endpoints need explicit descriptions. Reject clauses where
            # unrelated words compete with the named subject or action.
            if not needed or matched != needed:
                continue
            # Test precision after ranking. Dropping a noisy but more specific
            # endpoint can otherwise admit an event about another subject.
            if 5 * len(words & (parts[0] | parts[1])) < 3 * len(words):
                ambiguous.add((i, d))
            score = (len(matched), len((parts[1 - side] - needed) & words))
            choices[i, d] = max(score, choices.get((i, d), (0, 0)))
        if not choices:
            return None
        best = [k for k, v in choices.items() if v == max(choices.values())]
        if len(best) != 1 or best[0] in ambiguous:
            return None
        selected.append(best[0])
    (ia, a), (ib, b) = selected
    if ia == ib or a == b:
        return None
    lo, hi = sorted([a, b])
    value = (hi - lo).days
    if unit == "weeks":
        if value % 7:
            return None
        value //= 7
    if unit == "months":
        value = 12 * (hi.year - lo.year) + hi.month - lo.month
        if month_shift(lo, value) != hi:
            return None
    return Decision(
        "between", str(value), tuple(sorted([ia, ib])), (lo.isoformat(), hi.isoformat())
    )


def total(question, phrases):
    match = NOUN.search(question)
    if not match or not COMBINE.search(question) or EXCLUDE.search(question):
        return None
    noun = keys(match[1])
    unit = stem(match[1].casefold().split()[-1])
    scope = keys(question) - noun - keys("spend take use")
    if not noun or not scope:
        return None
    values = {}
    seen = set()
    covered = set()
    for i, text in phrases:
        if OTHER.search(text) or not PERSONAL.search(text):
            continue
        # Time spent before/after an activity is not time spent on it.
        text = re.split(
            r"\b(?:before|after|instead of|prior to)\b",
            text,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        words = keys(text)
        if not noun <= words or not words & scope:
            continue
        bare = STAMP.sub(" ", text)
        amounts = list(QUANTITY.finditer(bare))
        if len(amounts) != 1:
            return None
        token = amounts[0]
        following = re.match(r"\s+([\w -]+)", bare[token.end() :])
        if not following or unit not in {
            stem(s.casefold()) for s in following[1].split()[: len(noun) + 1]
        }:
            return None
        if i in values or tuple(units(text)) in seen:
            return None
        seen.add(tuple(units(text)))
        values[i] = int(token[0]) if token[0].isdigit() else NUMBER[token[0].casefold()]
        covered |= words
    if len(values) < 2 or not scope <= covered:
        return None
    if re.search(r"\bboth\b", question, re.IGNORECASE) and len(values) != 2:
        return None
    return Decision(
        "sum", str(sum(values.values())), tuple(values), tuple(values.values())
    )


def decide(question, now, records, reply=None):
    """Return zero-based source indices. No label, data type or session hint is needed."""
    body = question.split("?", 1)[0].strip()
    phrases = list(observations(records, now))
    if UNITS.match(body):
        parsed = dates(body)
        return duration(parsed, records, phrases) if parsed else None
    if NOUN.search(body) and COMBINE.search(body):
        return total(body, phrases)
    if not reply or reply.get("status") != "answered":
        return None
    answer = units(reply["text"])
    ids = reply["indices"]
    if (
        not answer
        or answer == ["unknown"]
        or not ids
        or any(type(i) is not int or not 0 <= i < len(records) for i in ids)
    ):
        return None
    kept = []
    for i, text in phrases:
        if i not in ids or not keys(body) & keys(text):
            continue
        words = units(text)
        if any(
            words[j : j + len(answer)] == answer
            for j in range(len(words) - len(answer) + 1)
        ):
            kept.append(i)
    if len(kept) != 1:
        return None
    return Decision("literal", reply["text"], tuple(kept))
