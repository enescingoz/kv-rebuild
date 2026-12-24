"""Compare action parsing with its previous arithmetic control and optional noun types."""

import argparse
import json
import os
from collections import Counter
from dataclasses import asdict, replace
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from action_counts import calculate
from contrast_memory_eval import digest
from longmemeval import DATA_SHA
from noun_types import ARCHIVE, NounTypes
from operand_trial import FIXTURES, Result, cases, measure
from operands import Similarity, Turn, execute, shortlist
from turn_calendar import timestamp

FRESH = FIXTURES.with_name("operands2.json")


def check(turns, now, question, taxonomy, scoped=False):
    needed = calculate(question, now, turns, taxonomy=taxonomy, scoped=scoped)
    if turns:
        item = next((t for t in turns if t.role == "user"), turns[0])
        later = (timestamp(now) + timedelta(days=1)).strftime("%Y/%m/%d (%a) %H:%M")
        for extra in (
            item,
            replace(item, session=-1, role="assistant", date=now),
            Turn(-2, 0, later, "user", "Correction. I never did this. " + item.text),
        ):
            if (
                calculate(
                    question,
                    now,
                    [extra, *reversed(turns)],
                    taxonomy=taxonomy,
                    scoped=scoped,
                )
                != needed
            ):
                raise ValueError("Result changed under a harmless perturbation")
    return needed


def result(value, turns, now):
    if value is None:
        return Result("", ())
    for c in value.sources:
        original = next(t for t in turns if t.turn == c.turn and t.session == c.session)
        if (
            original.date != c.timestamp
            or original.role != "user"
            or timestamp(c.timestamp) > timestamp(now)
            or c.start < 0
            or original.text[c.start : c.start + len(c.text)] != c.text
        ):
            raise ValueError("Citation outside user history")
    return Result(str(value.number), value.sources, value.values)


def run(args):
    start = perf_counter()
    synthetic = args.data is None
    path = args.data or (FRESH if args.fresh else FIXTURES)
    if not synthetic and digest(path) != DATA_SHA:
        raise ValueError("Expected pinned histories")
    taxonomy = NounTypes(args.wordnet)
    decisions = {}
    checks = 0
    for i, q, now, turns in cases(path, synthetic):
        rows = shortlist(turns, q, now)
        a = execute(q, now, rows, Similarity())
        b = calculate(q, now, turns)
        c = check(turns, now, q, taxonomy, args.scoped)
        checks += 3 * bool(turns)
        decisions[i] = {
            k: result(v, turns, now)
            for k, v in (("control", a), ("actions", b), ("taxonomy", c))
        }
        if len(decisions) % 20 == 0:
            print(len(decisions), round(perf_counter() - start, 2), flush=True)
    raw = json.dumps(
        decisions,
        sort_keys=True,
        default=lambda o: o.isoformat() if isinstance(o, date) else asdict(o),
    ).encode()
    frozen = sha256(raw).hexdigest()
    scores = measure(path, synthetic, decisions)
    totals = {}
    if len(decisions) != (48 if synthetic else 163):
        raise ValueError("Wrong number of inputs")
    for group, methods in scores.items():
        if group.endswith("_late"):
            continue
        for method, counts in methods.items():
            totals.setdefault(method, Counter()).update(counts)
    return {
        "decisions_sha256": frozen,
        "dataset": digest(path),
        "synthetic": synthetic,
        "fresh": args.fresh and not args.scoped,
        "scoped": args.scoped,
        "questions": len(decisions),
        "checks": checks,
        "scores": scores,
        "totals": totals,
        "seconds": perf_counter() - start,
        "taxonomy": ARCHIVE,
        "code": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "action_trial",
                "action_counts",
                "noun_types",
                "operand_trial",
                "operands",
                "amount_memory",
                "elapsed_time",
                "turn_calendar",
            )
        },
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--fresh", action="store_true")
    g.add_argument("--data", type=Path)
    p.add_argument("--scoped", action="store_true")
    p.add_argument("--wordnet", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use fresh output paths")
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
