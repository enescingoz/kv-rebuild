"""Return local token ranges for dated events, or defer when an excerpt is ambiguous."""

import re
from dataclasses import dataclass

from elapsed_time import answer


@dataclass(frozen=True)
class Source:
    session: int
    header: tuple[int, int]
    span: tuple[int, int]
    date: str
    quote: str


def locate(doc, quote):
    """Offsets in the original decoded user message. Ignore assistant matches."""
    tags = list(re.finditer(r"^(user|assistant): ", doc, re.MULTILINE))
    for i, tag in enumerate(tags):
        if tag[1] != "user":
            continue
        end = tags[i + 1].start() if i + 1 < len(tags) else len(doc)
        pos = doc.find(quote, tag.end(), end)
        if pos >= 0:
            return pos
    return None


def token_span(tape, tok, bounds, doc, start, text):
    enc = tok.encode(doc, add_special_tokens=False)
    base, end = bounds
    if enc.ids != tape.read(base, end).tolist():
        raise ValueError("Archived IDs do not match the tokenizer")
    indices = [
        i for i, (a, b) in enumerate(enc.offsets) if a < start + len(text) and b > start
    ]
    if not indices:
        return None
    span = base + indices[0], base + indices[-1] + 1
    if not base <= span[0] < span[1] <= end:
        raise ValueError("Source outside selected session")
    recovered = tok.decode(tape.read(*span).tolist(), skip_special_tokens=False)
    return span if text in recovered else None


def trace(tape, tok, docs, evidence, event):
    """Bind each quoted sentence to one original session with the same timestamp."""
    date = evidence[event["header"] :].split("\n", 1)[0]
    quote = evidence[event["start"] : event["end"]].removeprefix("User: ").strip()
    if not date or not quote:
        return None
    candidates = []
    for i, (span, doc) in docs.items():
        if not doc.startswith(date + "\n"):
            continue
        pos = locate(doc, quote)
        if pos is not None:
            candidates.append((i, span, doc, pos))
    if len(candidates) != 1:
        return None
    i, span, doc, pos = candidates[0]
    loc = token_span(tape, tok, span, doc, pos, quote)
    header = token_span(tape, tok, span, doc, 0, date)
    if not loc or not header:
        return None
    return Source(i, header, loc, event["date"], quote)


def from_hits(tape, tok, bounds, selected, question, current):
    """bounds contains only sessions authorized for the caller. Hits are relative."""
    from focused_qa import focus

    if (
        len(selected) != 5
        or len(set(selected)) != 5
        or any(i < 0 or i >= len(bounds) for i in selected)
    ):
        raise ValueError("Need five distinct hits within the specified history")
    docs = {}
    for i in selected:
        lo, hi = bounds[i]
        if not 0 <= lo < hi <= tape.size:
            raise ValueError("Invalid session bounds")
        doc = tok.decode(tape.read(lo, hi).tolist(), skip_special_tokens=False)
        docs[i] = ((lo, hi), doc)
    evidence = focus(question, [doc for _, doc in docs.values()])
    result = answer(question, current, evidence)
    if result is None:
        return None
    sources = [trace(tape, tok, docs, evidence, x) for x in result["events"]]
    if any(x is None for x in sources):
        return None
    return result["text"], sources


def ask(search, lo, hi, question, current):
    """Search exactly one allowed history. Return None if the tool cannot cite it."""
    rankings, _ = search.search(question, {"own": (lo, hi)})
    hits = [int(i) - lo for i in rankings["own"]["fused"][:5]]
    if len(hits) < 5:
        return None
    bounds = [search.index.span(i) for i in range(lo, hi)]
    return from_hits(search.tape, search.tokenizer, bounds, hits, question, current)
