"""Route two answers from one reader and replay the choices without generating text."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from citation_audit import digest, source_key
from refusal_gate import decide, paired

POLICIES = ("short_first", "fallback", "hold_retries", "check_retries")


def choose(policy, abstained, status, retried, relevance=None):
    """Use only live decision signals. Relevance is optional except for retry checks."""
    if policy not in POLICIES or type(retried) is not bool:
        raise ValueError("Invalid routing policy or retry flag")
    state = decide(abstained, status, "short_first")
    if abstained or state == "invalid":
        return state
    if state == "unknown":
        # A voluntary refusal and a failed formatting retry are different signals.
        return "short" if policy != "short_first" and not retried else "unknown"
    if retried:
        if policy == "hold_retries":
            return "withheld"
        if policy == "check_retries":
            if not relevance or not all(math.isfinite(s) for s in relevance):
                raise ValueError("Missing or invalid relevance for cited retry")
            if max(relevance) <= 0:
                return "withheld"
    return "cited"


def answer(
    reader,
    tape,
    tok,
    bounds,
    dates,
    sessions,
    hits,
    question,
    date,
    *,
    policy="short_first",
    ranker=None,
):
    """Return provenance explicitly. A short fallback never acquires citations."""
    import bounded_citations
    import cited_reader
    import focused_qa
    import reader_trial
    from memory_qa import units
    from message_neural import relevance
    from time_scope import visible

    if policy not in POLICIES or (policy == "check_retries" and ranker is None):
        raise ValueError("Unknown policy or missing retry ranker")
    if not len(dates) == len(bounds) == len(sessions):
        raise ValueError("Mismatched history")
    if hits is None:
        from time_scope import rank

        hits = rank(sessions, dates, question, date)[:5]
    if (
        len(hits) > 5
        or any(type(h) is not int for h in hits)
        or len(set(hits)) != len(hits)
        or not set(hits) <= set(visible(dates, date))
    ):
        raise ValueError("Repeated or ineligible session")
    if len(hits) < 5:
        return {"status": "insufficient_history", "text": "", "sources": []}
    # Validate the archived text against the trusted date and role metadata
    # before the first prompt sees any untrusted content.
    records = cited_reader.select(tape, tok, bounds, dates, sessions, hits, question)
    docs = reader_trial.select(tape, tok, bounds, hits)
    text, _ = focused_qa.short_answer(
        reader, date, question, focused_qa.focus(question, docs)
    )
    if not units(text):
        return {"status": "invalid", "text": "", "sources": []}
    if units(text) == ["unknown"]:
        return {"status": "unknown", "text": "", "sources": []}
    reply = bounded_citations.read(reader, records, date, question)
    scores = None
    if policy == "check_retries" and reply["retried"] and reply["status"] == "answered":
        scores = relevance(ranker, reply["sources"], question)
    status = choose(policy, False, reply["status"], reply["retried"], scores)
    if status == "cited":
        return {"status": status, "text": reply["text"], "sources": reply["sources"]}
    return {"status": status, "text": text if status == "short" else "", "sources": []}


def cited_scores(records, scores, sources):
    indexed = {source_key(r): s for r, s in zip(records, scores, strict=True)}
    keys = [source_key(r) for r in sources]
    if (
        len(indexed) != len(records)
        or len(set(keys)) != len(keys)
        or not set(keys) <= indexed.keys()
    ):
        raise ValueError("Repeated citation or source outside question")
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("Invalid relevance score")
    return [indexed[k] for k in keys]


def summarize(pairs, choices):
    """Labels are consulted only for scoring a completed vector of choices."""
    pos, neg = [], []
    for (short, cited), choice in zip(pairs, choices, strict=True):
        if cited["unanswerable"]:
            neg.append(choice)
        else:
            pos.append((choice, {"short": short, "cited": cited}.get(choice)))
    accepted = [r for _, r in pos if r is not None]
    hits = sum(r["exact"] for r in accepted)
    return {
        "answerable": len(pos),
        "missing": len(neg),
        "attempts": len(accepted),
        "uncited": sum(c == "short" for c, _ in pos),
        "exact": hits,
        "exact_cited": sum(
            r["exact"] and r["labelled_turns"] for c, r in pos if c == "cited"
        ),
        "word_f1": mean(r["f1"] if r else 0.0 for _, r in pos),
        "missing_guesses": sum(c in ("cited", "short") for c in neg),
        "missing_uncited": neg.count("short"),
        **{
            c: {"answerable": sum(v == c for v, _ in pos), "missing": neg.count(c)}
            for c in ("unknown", "withheld", "invalid")
        },
    }


def run(root, pack_path=None, progress_path=None):
    if bool(pack_path) != bool(progress_path):
        raise ValueError("Use both the original private pack and relevance checkpoint")
    names = ["reader-4b", "citation-4b", "retry-4b", "retry-4b-audit"]
    hashes = {k: digest(root / (k + ".json")) for k in names}
    short, first, retry, audit = [
        json.loads((root / (k + ".json")).read_bytes()) for k in names
    ]
    if (
        audit["sha256"]["baseline"] != hashes["reader-4b"]
        or audit["sha256"]["trial"] != hashes["retry-4b"]
        or retry["sha256"]["trial"] != hashes["citation-4b"]
    ):
        raise ValueError("Unmatched audit or retry")
    pairs = list(paired(short, retry, audit))
    if len(pairs) != 500:
        raise ValueError("Incomplete paired run")
    relevance = [None] * len(pairs)
    eligible = []
    if pack_path:
        neural = root / "message-neural.json"
        verified = json.loads(neural.read_bytes())["sha256"]
        private = json.loads(progress_path.read_bytes())
        expected = {
            k: verified[k]
            for k in ("pack", "rankings", "minilm", "tokenizer", "script", "semantic")
        }
        if (
            private["inputs"] != expected
            or verified["trial"] != hashes["retry-4b"]
            or digest(pack_path) != verified["pack"]
            or verified["pack"] != retry["sha256"]["pack"]
        ):
            raise ValueError("Unmatched relevance inputs")
        samples = json.loads(pack_path.read_bytes())["samples"]
        from turn_calendar import timestamp

        eligible = [
            i
            for i, s in enumerate(samples)
            if all(timestamp(r["date"]) <= timestamp(s["date"]) for r in s["records"])
        ]
        relevance = [
            cited_scores(sample["records"], scores, b["sources"])
            for sample, scores, (_, b) in zip(
                samples, private["scores"], pairs, strict=True
            )
        ]
        hashes.update(
            neural=digest(neural), progress=digest(progress_path), pack=verified["pack"]
        )
    decisions = {k: [] for k in POLICIES if k != "check_retries" or pack_path}
    for i, ((a, b), old, values) in enumerate(
        zip(pairs, first["queries"], relevance, strict=True)
    ):
        retried = old["status"] == "invalid"
        if old["row"] != i or retried != ("retry_s" in b) or (not retried and b != old):
            raise ValueError("Invalid replay alignment")
        for policy, choices in decisions.items():
            choices.append(choose(policy, a["abstained"], b["status"], retried, values))
    report = {
        "sha256": {**hashes, "script": digest(Path(__file__))},
        "methods": {k: summarize(pairs, v) for k, v in decisions.items()},
    }
    if pack_path:
        report["no_later_excerpt"] = {
            k: summarize([pairs[i] for i in eligible], [v[i] for i in eligible])
            for k, v in decisions.items()
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("runs/research"))
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--progress", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.reports, args.pack, args.progress)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["methods"])
