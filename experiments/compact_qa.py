"""Ask from five excerpts, expanding only after a malformed reply."""

import argparse
import json
from pathlib import Path

from citation_audit import digest
from refusal_gate import paired, summarize
from shortlist import select
from time_scope import rank, visible


def expand(status):
    if status not in {"answered", "invalid", "unknown"}:
        raise ValueError("Unexpected answer status")
    return status == "invalid"


def answer(
    reader,
    tape,
    tok,
    bounds,
    dates,
    sessions,
    question,
    date,
    *,
    hits=None,
    check_first=True,
):
    """One authorized history with trusted timestamps and roles. Never promote an uncited answer."""
    import bounded_citations
    import cited_reader
    import focused_qa
    import reader_trial
    from memory_qa import units

    if not len(dates) == len(bounds) == len(sessions):
        raise ValueError("Mismatched source metadata")
    if hits is None:
        hits = rank(sessions, dates, question, date)[:5]
    if (
        len(hits) > 5
        or any(type(i) is not int for i in hits)
        or len(set(hits)) != len(hits)
        or not set(hits) <= set(visible(dates, date))
    ):
        raise ValueError("Repeated or ineligible source")
    empty = {"text": "", "sources": [], "expanded": False}
    if len(hits) < 5:
        return {**empty, "status": "insufficient_history"}
    records = cited_reader.select(tape, tok, bounds, dates, sessions, hits, question)
    if not records:
        return {**empty, "status": "insufficient_history"}
    if check_first:
        docs = reader_trial.select(tape, tok, bounds, hits)
        text, _ = focused_qa.short_answer(
            reader, date, question, focused_qa.focus(question, docs)
        )
        if not units(text):
            return {**empty, "status": "invalid"}
        if units(text) == ["unknown"]:
            return {**empty, "status": "unknown"}
    compact = select(records, hits, question, min(5, len(records)))
    reply = cited_reader.ask(reader, compact, date, question)
    wider = expand(reply["status"]) and len(compact) < len(records)
    if wider:
        reply = bounded_citations.read(reader, records, date, question)
    elif expand(reply["status"]):
        reply = bounded_citations.retry(reader, records, date, question)
    # Local indices refer to different prompts. Return original source spans only.
    return {**{k: reply[k] for k in ("status", "text", "sources")}, "expanded": wider}


def replay(root):
    hashes = {}

    def report(name):
        path = root / (name + ".json")
        hashes[name] = digest(path)
        return json.loads(path.read_bytes())

    gate = report("reader-4b")

    def checked(name):
        trial = report(name)
        audit = report(name + "-audit")
        if (
            audit["sha256"]["trial"] != hashes[name]
            or audit["sha256"]["baseline"] != hashes["reader-4b"]
        ):
            raise ValueError("Changed reader or source audit")
        return list(paired(gate, trial, audit))

    compact = checked("short5-4b")
    full = checked("retry-4b")
    if len(compact) != 500 or sum(r["unanswerable"] for _, r in compact) != 30:
        raise ValueError("Incomplete trial")
    merged = []
    expanded = []
    for (a, q), (_, r) in zip(compact, full, strict=True):
        if q["archive"] != r["archive"]:
            raise ValueError("Different histories")
        wider = expand(q["status"])
        expanded.append(wider)
        if wider:
            merged.append((a, {**r, "seconds": q["seconds"] + r["seconds"]}))
        else:
            merged.append((a, q))
    return {
        "reports": hashes,
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "compact_qa",
                "refusal_gate",
                "shortlist",
                "cited_reader",
                "bounded_citations",
            )
        },
        "expansions": sum(expanded),
        "expansions_with_gate": sum(
            x and not a["abstained"]
            for x, (a, _) in zip(expanded, compact, strict=True)
        ),
        "methods": {
            name: {mode: summarize(rows, mode) for mode in ("cited", "short_first")}
            for name, rows in (
                ("original", full),
                ("compact", compact),
                ("expand_on_invalid", merged),
            )
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = replay(a.reports)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
