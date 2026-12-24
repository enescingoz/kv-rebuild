"""Opt-in cited reader for one authorized history with a wider evidence search."""

from dataclasses import asdict

import bounded_citations
from broad_evidence import cost, pick
from cited_reader import select, session_messages
from time_scope import rank


def evidence(tape, tok, bounds, dates, sessions, question, current):
    """Fetch only in-scope turns. Preserve absolute citations in the caller's tape."""
    if not len(bounds) == len(dates) == len(sessions):
        raise ValueError("Mismatched session metadata")
    previous = 0
    for lo, hi in bounds:
        if not previous <= lo < hi <= tape.size:
            raise ValueError("Invalid or overlapping history bounds")
        previous = hi
    hits = rank(sessions, dates, question, current)[:10]
    if len(hits) < 5:
        return []
    base = select(tape, tok, bounds, dates, sessions, hits[:5], question)
    records = list(base)
    for order, s in enumerate(hits[5:], 5):
        records.extend(
            asdict(r)
            for r in session_messages(
                tape, tok, bounds[s], s, dates[s], sessions[s], question, order
            )
        )
    records.sort(key=lambda r: (r["date"], r["session"], r["turn"], r["span"][0]))
    return pick(records, hits, current, question, cost(base, current, question), False)


def answer(reader, tape, tok, bounds, dates, sessions, question, current):
    """Use a loaded MLX reader and the archive tokenizer. Decline an empty selection."""
    records = evidence(tape, tok, bounds, dates, sessions, question, current)
    if not records:
        return {
            "status": "insufficient_history",
            "text": "",
            "indices": [],
            "sources": [],
            "retried": False,
            "prompt": 0,
        }
    return bounded_citations.read(reader, records, current, question)
