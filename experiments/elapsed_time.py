"""Find explicit event dates in retrieved user messages and compare calendar dates.

Only dates in the selected excerpts may support an answer. Offsets are Unicode
character offsets into that exact string. None means defer to the usual reader.
"""

import calendar
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from math import log

UNITS = re.compile(r"^how many (days|weeks|months)\b", re.IGNORECASE)
MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if i}
WEEKDAYS = {d.lower(): i for i, d in enumerate(calendar.day_name)}
NUMBERS = {
    w: i
    for i, w in enumerate(
        [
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
        ]
    )
}
NUMBERS.update(a=1, an=1)
MONTH = "|".join(MONTHS)
DAY = r"\d{1,2}(?:st|nd|rd|th)?"
STAMP = re.compile(
    rf"\b(?:\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}|today|yesterday|last night"
    rf"|last (?:{'|'.join(WEEKDAYS)})|(?:\d+|{'|'.join(NUMBERS)}) (?:days?|weeks?|months?) ago"
    rf"|(?:(?:{MONTH}) {DAY}|{DAY} (?:of )?(?:{MONTH}))(?:,? \d{{4}})?)\b",
    re.IGNORECASE,
)
HEADER = re.compile(r"^(\d{4}/\d{2}/\d{2}) \(\w{3}\) \d\d:\d\d\s*$")
OMIT = frozenset(
    """a about after ago along am an and are as at back be been before between by came could day days did do during for first from get had has have how i in into is it last many me month months my new of on or our recently since that the then this time to today took was week weeks went when where which while with you""".split()  # noqa: SIM905
)
VERBS = {
    "bought": "buy",
    "purchased": "buy",
    "purchase": "buy",
    "saw": "see",
    "received": "receive",
    "got": "receive",
    "visited": "visit",
    "attended": "attend",
    "started": "start",
    "began": "start",
    "finished": "finish",
    "met": "meet",
    "read": "read",
    "watched": "watch",
    "ran": "run",
}


def terms(text):
    tokens = set()
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in OMIT:
            continue
        w = VERBS.get(word, word)
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        tokens.add(w)
    return tokens


def month_shift(d, months):
    y, m = divmod(d.year * 12 + d.month - 1 + months, 12)
    return date(y, m + 1, min(d.day, calendar.monthrange(y, m + 1)[1]))


def resolve(stamp, as_of):
    """A missing year means the latest valid past occurrence. Ignore future events."""
    v = stamp.lower()
    if v == "today":
        return as_of
    if v in ("yesterday", "last night"):
        return as_of - timedelta(days=1)
    if v.startswith("last "):
        return as_of - timedelta(days=((as_of.weekday() - WEEKDAYS[v[5:]]) % 7 or 7))
    if v.endswith(" ago"):
        number, unit, _ = v.split()
        n = int(number) if number.isdigit() else NUMBERS[number]
        if unit.startswith("month"):
            return month_shift(as_of, -n)
        return as_of - timedelta(days=n * (7 if unit.startswith("week") else 1))
    if "/" in v or "-" in v:
        return date.fromisoformat(v.replace("/", "-"))
    m = next(MONTHS[w] for w in v.split() if w in MONTHS)
    nums = [int(n) for n in re.findall(r"\d+", v)]
    year = (
        nums[1]
        if len(nums) == 2
        else as_of.year - int((m, nums[0]) > (as_of.month, as_of.day))
    )
    return date(year, m, nums[0])


@dataclass(frozen=True)
class Event:
    when: date
    start: int
    end: int
    anchor: int
    words: frozenset


def events(evidence):
    offset = 0
    dt = None
    anchor = None
    for line in evidence.splitlines(keepends=True):
        start = offset
        offset += len(line)
        header = HEADER.match(line)
        if header:
            dt = date.fromisoformat(header[1].replace("/", "-"))
            anchor = start
            continue
        if not line.startswith("User: ") or dt is None:
            continue
        for sentence in re.finditer(r"[^.!?\n]+", line):
            text = sentence[0]
            if re.search(
                r"\b(?:not|never|didn['’]t|will|planning|might|maybe|would|if)\b",
                text,
                re.IGNORECASE,
            ):
                continue
            stamps = list(STAMP.finditer(text))
            for j, item in enumerate(stamps):
                try:
                    d = resolve(item[0], dt)
                except (ValueError, OverflowError):
                    continue
                if d > dt:
                    continue
                left = max(0, item.start() - 180, stamps[j - 1].end() if j else 0)
                right = min(
                    len(text),
                    item.end() + 180,
                    stamps[j + 1].start() if j + 1 < len(stamps) else len(text),
                )
                base = start + sentence.start()
                words = terms(
                    text[left : item.start()] + " " + text[item.end() : right]
                )
                yield Event(d, base + left, base + right, anchor, frozenset(words))


def endpoints(question):
    """Return requested unit and one or two event descriptions."""
    match = UNITS.match(question)
    if not match:
        return None
    rest = question[match.end() :].strip().casefold().rstrip("?")
    if rest.startswith("ago "):
        return match[1].lower(), [rest[4:]]
    if "between " in rest:
        desc = rest.split("between ", 1)[1]
        parts = re.split(r" and (?=the (?:day|time) |when |my |i )", desc, maxsplit=1)
        if len(parts) != 2:
            parts = desc.split(" and ", 1)
    elif "since " in rest:
        parts = rest.split("since ", 1)[1].split(" when ", 1)
    elif rest.startswith("before "):
        parts = re.split(r" did (?=i )", rest[7:], maxsplit=1)
    elif " after " in rest:
        parts = rest.split(" after ", 1)
    else:
        return None
    if len(parts) != 2:
        return None
    return match[1].lower(), parts


def select(description, candidates, counts):
    ask = terms(description)
    if not ask:
        return None
    weights = {w: 1 + log((len(candidates) + 1) / (counts[w] + 1)) for w in ask}
    by_date = {}
    for item in candidates:
        hit = ask & item.words
        if not hit or (len(hit) < 2 and max(map(len, hit)) < 5):
            continue
        score = sum(weights[w] for w in sorted(hit)) / sum(
            weights[w] for w in sorted(weights)
        )
        if item.when not in by_date or by_date[item.when][0] < score:
            by_date[item.when] = score, item
    top = sorted(by_date.values(), key=lambda x: -x[0])
    if not top or top[0][0] < 0.48 or (len(top) > 1 and top[0][0] - top[1][0] < 0.12):
        return None
    return top[0][1]


def answer(question, current, evidence, *, eligible=None):
    spec = endpoints(question)
    if not spec:
        return None
    unit, descriptions = spec
    now = date.fromisoformat(current[:10].replace("/", "-"))
    candidates = [x for x in events(evidence) if x.when <= now]
    picked = []
    for desc in descriptions:
        pool = (
            candidates
            if eligible is None
            else [x for x in candidates if eligible(desc, x)]
        )
        counts = Counter(w for x in pool for w in x.words)
        x = select(desc, pool, counts)
        if not x:
            return None
        picked.append(x)
    first, second = sorted(
        [x.when for x in picked] + ([now] if len(picked) == 1 else [])
    )
    if first == second and len(picked) == 2:
        return None
    delta = (second - first).days
    if unit == "weeks":
        if delta % 7:
            return None
        delta //= 7
    elif unit == "months":
        delta = (second.year - first.year) * 12 + second.month - first.month
        if month_shift(first, delta) != second:
            return None
    label = unit[:-1] if delta == 1 else unit
    return {
        "text": f"{delta} {label}",
        "events": [
            {
                "date": x.when.isoformat(),
                "header": x.anchor,
                "start": x.start,
                "end": x.end,
            }
            for x in picked
        ],
    }
