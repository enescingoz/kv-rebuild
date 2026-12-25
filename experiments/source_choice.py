"""Select a whole reply by comparing the strongest message each reply cites."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import median

import compact_qa
import reader_choices
from citation_audit import digest
from reader_choices import cited_scores
from time_check import fingerprint
from time_scope import rank
from turn_calendar import timestamp


def prefer_wider(narrow, wide):
    """Keep the first answer on ties. Never mix one answer with another's sources."""
    if not narrow or not wide or not all(isfinite(s) for s in (*narrow, *wide)):
        raise ValueError("Expected two sets of finite citation scores")
    return max(wide) > max(narrow)


def answer(reader, ranker, tape, tok, bounds, dates, sessions, question, date):
    """Compare cited responses only after the short reader accepts the question."""
    import bounded_citations
    import cited_reader
    from message_neural import relevance

    hits = rank(sessions, dates, question, date)[:5]
    initial = compact_qa.answer(
        reader, tape, tok, bounds, dates, sessions, question, date, hits=hits
    )
    if initial["expanded"] or initial["status"] != "answered":
        return initial
    records = cited_reader.select(tape, tok, bounds, dates, sessions, hits, question)
    if len(records) <= 5:
        return initial
    weights = relevance(ranker, records, question)
    small = cited_scores(records, weights, initial["sources"])
    # No set of legal citations can beat an answer already citing a maximum.
    if not prefer_wider(small, weights):
        return initial
    other = bounded_citations.read(reader, records, date, question)
    if other["status"] != "answered":
        return {**initial, "expanded": True}
    wide = cited_scores(records, weights, other["sources"])
    pick = other if prefer_wider(small, wide) else initial
    return {**{k: pick[k] for k in ("status", "text", "sources")}, "expanded": True}


def decide(abstained, small, wide, pool, *, policy):
    """Inputs contain just statuses and scores, no answer text or gold labels."""
    if policy not in {"compact", "compare", "early", "withhold_retry"}:
        raise ValueError("Unknown policy")
    for state, scores in (small, wide):
        if (
            state not in {"answered", "unknown", "invalid"}
            or (state == "answered") != bool(scores)
            or not all(isfinite(s) for s in scores)
        ):
            raise ValueError("Invalid reply")
    if abstained:
        return "gate", False
    if small[0] == "invalid":
        if policy == "withhold_retry" and wide[1] and max(wide[1]) <= 0:
            return "withheld", True
        return "wide", True
    if policy == "compact" or small[0] == "unknown":
        return "small", False
    if policy != "compare" and not prefer_wider(small[1], pool):
        return "small", False
    use = wide[1] and prefer_wider(small[1], wide[1])
    return "wide" if use else "small", True


def measure(rows, choices):
    counts = Counter()
    times = []
    matches = []
    for (gate, short, wide), (choice, expand) in zip(rows, choices, strict=True):
        counts["expansions"] += int(expand)
        counts["replacements"] += choice == "wide" and short["status"] == "answered"
        times.append(
            gate["read_and_generate_s"]
            + (short["seconds"] if choice != "gate" else 0)
            + (wide["seconds"] if expand else 0)
        )
        selected = wide if choice == "wide" else short
        state = {"gate": "unknown", "withheld": "withheld"}.get(
            choice, selected["status"]
        )
        kind = "missing" if selected["unanswerable"] else "positive"
        counts[kind] += 1
        counts[f"{kind}_{state}"] += 1
        if kind == "positive":
            hit = state == "answered" and selected["exact"]
            marked = hit and selected["labelled_turns"]
            counts["exact"] += hit
            counts["exact_cited"] += marked
            matches.append(marked)
    return {
        **counts,
        "median_reader_only_s": median(times),
        "choices_sha256": fingerprint(choices),
    }, matches


def replay(root, pack, progress):
    # Reuse the trial and pack integrity checks, including both independent audits.
    original = compact_qa.replay(root)
    verified = reader_choices.run(root, pack, progress)
    sample = json.loads(pack.read_bytes())["samples"]
    scores = json.loads(progress.read_bytes())["scores"]
    queries = []
    for name in ("reader-4b", "short5-4b", "retry-4b"):
        path = root / (name + ".json")
        if digest(path) != original["reports"][name]:
            raise ValueError("Changed predictions")
        queries.append(json.loads(path.read_bytes())["queries"])
    rows = list(zip(*queries, strict=True))
    decisions = {name: [] for name in ("compact", "compare", "early", "withhold_retry")}
    eligible = []
    for item, values, (gate, small, wide) in zip(sample, scores, rows, strict=True):
        if len(item["records"]) <= 5 or item["archive"] != small["archive"]:
            raise ValueError("Unexpected evidence pool")
        eligible.append(
            all(
                timestamp(r["date"]) <= timestamp(item["date"]) for r in item["records"]
            )
        )
        candidates = [
            (x["status"], cited_scores(item["records"], values, x["sources"]))
            for x in (small, wide)
        ]
        for name, frozen in decisions.items():
            frozen.append(decide(gate["abstained"], *candidates, values, policy=name))

    if any(
        a[0] != b[0]
        for a, b in zip(decisions["compare"], decisions["early"], strict=True)
    ):
        raise ValueError("Early exit changed the selected response")

    def evaluate(mask):
        cases = [x for x, keep in zip(rows, mask, strict=True) if keep]
        result = {}
        for name, predictions in decisions.items():
            picks = [x for x, keep in zip(predictions, mask, strict=True) if keep]
            result[name], hits = measure(cases, picks)
            if name == "compact":
                baseline = hits
            else:
                pairs = list(zip(baseline, hits, strict=True))
                result[name].update(
                    gained=pairs.count((False, True)), lost=pairs.count((True, False))
                )
        return result

    return {
        "sha256": {
            **original["reports"],
            **verified["sha256"],
            "choice_script": digest(Path(__file__)),
        },
        "all_dates": evaluate([True] * len(rows)),
        "no_later_excerpt": evaluate(eligible),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("runs/research"))
    for name in ("pack", "progress", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    result = replay(a.reports, a.pack, a.progress)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
