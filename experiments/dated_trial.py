"""Reopen original token spans supporting calculated durations on LongMemEval-S."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

from tokenizers import Tokenizer

from dated_evidence import from_hits
from duration_score import compare
from elapsed_time import UNITS
from elapsed_trial import digest
from longmemeval import DATA_SHA, groups
from native import DEFAULT_MODEL


def collect(args):
    rank = json.loads(args.rankings.read_bytes())
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    if (
        digest(args.data) != DATA_SHA
        or rank["sha256"]["dataset"] != DATA_SHA
        or digest(args.model / "tokenizer.json") != rank["sha256"]["tokenizer"]
    ):
        raise ValueError("Use pinned question data, search and tokenizer")
    data = json.loads(args.data.read_bytes())
    results = []
    for j, (tape, spans, _, queries) in enumerate(groups(data, tok)):
        if sha256(tape.data).hexdigest() != rank["archives"][j]["tape_sha256"]:
            raise ValueError("Different archive")
        for i, lo, hi in queries:
            q = data[i]
            if not UNITS.match(q["question"]):
                continue
            row = rank["queries"][i]
            if row["row"] != i:
                raise ValueError("Unaligned question")
            hits = row["methods"]["fused"]["sessions"]
            start = perf_counter()
            value = from_hits(
                tape, tok, spans[lo:hi], hits, q["question"], q["question_date"]
            )
            elapsed = perf_counter() - start
            rec = {
                "row": i,
                "archive": j,
                "seconds": elapsed,
                "used": value is not None,
            }
            if value:
                label, sources = value
                cited = set()
                intervals = []
                # Only the scorer checks the original role fields and gold labels.
                for src in sources:
                    messages = q["haystack_sessions"][src.session]
                    char_match = any(
                        src.quote in msg["content"] and msg["role"] == "user"
                        for msg in messages
                    )
                    date = q["haystack_dates"][src.session]
                    a, b = spans[lo + src.session]
                    for bounds, term in ((src.header, date), (src.span, src.quote)):
                        decoded = tok.decode(
                            tape.read(*bounds).tolist(), skip_special_tokens=False
                        )
                        if not (
                            a <= bounds[0] < bounds[1] <= b
                            and term in decoded
                            and char_match
                        ):
                            raise ValueError("Source failed original message check")
                    intervals.append(
                        {
                            "session": src.session,
                            "header": src.header,
                            "quote": src.span,
                        }
                    )
                    cited.add(q["haystack_session_ids"][src.session])
                correct = (
                    not q["question_id"].endswith("_abs")
                    and compare(q["question"], label, q["answer"])["match"]
                )
                complete = set(q["answer_session_ids"]) <= cited
                rec.update(sources=intervals, correct=correct, complete=complete)
            results.append(rec)
        print(j + 1, len(results), flush=True)
    answered = [r for r in results if r["used"]]
    return {
        "dataset": DATA_SHA,
        "rankings": digest(args.rankings),
        "queries": results,
        "questions": len(results),
        "answered": len(answered),
        "correct": sum(x["correct"] for x in answered),
        "complete": sum(x["complete"] for x in answered),
        "both": sum(x["complete"] and x["correct"] for x in answered),
        "verified_quotes": sum(len(x["sources"]) for x in answered),
        "median_answered_s": median(x["seconds"] for x in answered)
        if answered
        else None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "rankings", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = p.parse_args()
    report = collect(args)
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print({k: v for k, v in report.items() if k != "queries"})
