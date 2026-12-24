"""Try a same-model refusal check and replay its decisions from paired reports."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from citation_audit import digest


def decide(abstained, status, mode):
    """Only the short reader's refusal and the cited reply status affect routing."""
    if type(abstained) is not bool or status not in ("answered", "unknown", "invalid"):
        raise ValueError("Invalid decision input")
    if mode not in ("cited", "cited_first", "short_first"):
        raise ValueError("Unknown policy")
    if abstained and (
        mode == "short_first" or (mode == "cited_first" and status == "answered")
    ):
        return "unknown"
    return status


def answer(reader, tape, tok, bounds, dates, sessions, hits, question, date):
    """Short-first policy. Use one loaded reader twice at most before a formatting retry."""
    import bounded_citations
    import cited_reader
    import focused_qa
    import reader_trial
    from memory_qa import units

    records = cited_reader.select(tape, tok, bounds, dates, sessions, hits, question)
    docs = reader_trial.select(tape, tok, bounds, hits)
    text, n = focused_qa.short_answer(
        reader, date, question, focused_qa.focus(question, docs)
    )
    if units(text) == ["unknown"]:
        return {
            "status": "unknown",
            "text": "",
            "indices": [],
            "sources": [],
            "retried": False,
            "short_prompt": n,
            "prompt": 0,
        }
    result = bounded_citations.read(reader, records, date, question)
    return {**result, "short_prompt": n}


def paired(first, second, audit):
    left, right = first["sha256"], second["sha256"]
    if (
        any(left[k] != right[k] for k in ("reader", "rankings", "dataset"))
        or left["rankings"] != audit["sha256"]["rankings"]
        or right["pack"] != audit["sha256"]["pack"]
        or left["dataset"] != audit["sha256"]["data"]
    ):
        raise ValueError("Require the same questions, reader and retrieval")
    for i, (a, b, c) in enumerate(
        zip(first["queries"], second["queries"], audit["queries"], strict=True)
    ):
        if (
            any(r["row"] != i for r in (a, b, c))
            or a["type"] != b["type"]
            or a["unanswerable"] != b["unanswerable"]
            or b["status"] != c["status"]
            or b["unanswerable"] != (c["stage"] == "missing_answer")
            or (
                not b["unanswerable"]
                and (
                    b["exact"] != c["exact"]
                    or b["labelled_turns"] != (c["stage"] == "cited_turn")
                )
            )
        ):
            raise ValueError("Misaligned audit")
        yield a, b


def summarize(pairs, mode):
    statuses = [decide(a["abstained"], b["status"], mode) for a, b in pairs]
    pos = []
    neg = []
    seconds = []
    for (a, b), state in zip(pairs, statuses, strict=True):
        short = mode == "short_first" or (
            mode == "cited_first" and b["status"] == "answered"
        )
        cited = mode != "short_first" or not a["abstained"]
        seconds.append(
            (a["read_and_generate_s"] if short else 0) + (b["seconds"] if cited else 0)
        )
        (neg if b["unanswerable"] else pos).append((b, state))
    answered = [b for b, s in pos if s == "answered"]
    return {
        "answerable": len(pos),
        "missing": len(neg),
        "answered": len(answered),
        "exact": sum(b["exact"] for b in answered),
        "exact_cited": sum(b["exact"] and b["labelled_turns"] for b in answered),
        "word_f1": sum(b["f1"] for b in answered) / len(pos),
        "false_refusal": sum(s == "unknown" for b, s in pos),
        "invalid_positive": sum(s == "invalid" for b, s in pos),
        "correct_refusal": sum(s == "unknown" for b, s in neg),
        "guesses": sum(s == "answered" for b, s in neg),
        "invalid_missing": sum(s == "invalid" for b, s in neg),
        "estimated_median_s": median(seconds),
        "estimated_mean_s": mean(seconds),
    }


def run(a):
    hashes = {k: digest(getattr(a, k)) for k in ("baseline", "trial", "audit")}
    hashes["script"] = digest(Path(__file__))
    audit = json.loads(a.audit.read_bytes())
    if any(audit["sha256"][k] != hashes[k] for k in ("baseline", "trial")):
        raise ValueError("Different audited predictions")
    pairs = list(
        paired(
            json.loads(a.baseline.read_bytes()), json.loads(a.trial.read_bytes()), audit
        )
    )
    if len(pairs) != 500 or sum(b["unanswerable"] for _, b in pairs) != 30:
        raise ValueError("Expected all 500 items")
    modes = {m: summarize(pairs, m) for m in ("cited", "cited_first", "short_first")}
    return {"sha256": hashes, "methods": modes}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "trial", "audit", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["methods"])
