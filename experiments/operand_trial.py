"""Blind comparison of whole-phrase answers and arithmetic on the same filtered turns."""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from amount_memory import SCREEN, singular
from contrast_memory_eval import digest, stream
from duration_score import compare
from elapsed_time import UNITS
from longmemeval import DATA_SHA
from memory_qa import evaluate
from operands import Clause, Similarity, Turn, execute, shortlist, specification
from relation_index import WEIGHTS as BGE
from relation_index import encoder
from span_reader import WEIGHTS, SpanReader
from time_pack import inputs
from time_scope import rank, visible
from turn_calendar import timestamp

FIXTURES = Path(__file__).with_name("fixtures") / "operands.json"


@dataclass(frozen=True)
class Result:
    answer: str
    sources: tuple[Clause, ...]
    operands: tuple[str, ...] = ()


def direct(reader, q, rows):
    hits = reader.spans(q, [c.text for c in rows[:5]])
    if not hits or hits[0].margin <= 0:
        return Result("", ())
    x = hits[0]
    c = rows[x.record]
    answer = c.text[x.start : x.end]
    return Result(answer, (replace(c, start=c.start + x.start, text=answer),))


def controls(turns, now, query, rows):
    if not turns:
        return 0
    tomorrow = (timestamp(now) + timedelta(days=1)).strftime("%Y/%m/%d (%a) %H:%M")
    sample = next((t for t in turns if t.role == "user"), turns[0])
    extra = [
        sample,
        replace(sample, session=-1, role="assistant", date=now),
        Turn(-2, 0, tomorrow, "user", f"Correction. I never did that. {query}"),
    ]
    for e in extra:
        if shortlist([e, *reversed(turns)], query, now) != rows:
            raise ValueError("Duplicate, echo or later correction changed selection")
    return len(extra)


def predict(turns, q, now, reader, model):
    rows = shortlist(turns, q, now)
    checked = controls(turns, now, q, rows)
    answers = {"span": direct(reader, q, rows)}
    for k, engine in (("lexical", Similarity()), ("semantic", Similarity(model))):
        x = execute(q, now, rows, engine)
        answers[k] = Result(str(x.number), x.sources, x.values) if x else Result("", ())
    original = {(t.session, t.turn): t for t in turns}
    for y in answers.values():
        for s in y.sources:
            t = original[s.session, s.turn]
            if (
                t.role != "user"
                or t.date != s.timestamp
                or timestamp(t.date) > timestamp(now)
                or s.start < 0
                or t.text[s.start : s.start + len(s.text)] != s.text
                or not s.text
            ):
                raise ValueError("Source cannot be verified")
    return answers, checked


def screen(q):
    if UNITS.match(q):
        return "duration"
    if SCREEN.search(q):
        return "count"
    return None


def cases(data, synthetic):
    if synthetic:
        for i, row in enumerate(json.loads(data.read_bytes())):
            yield (
                i,
                row["question"],
                row["now"],
                [Turn(j, 0, *t) for j, t in enumerate(row["turns"])],
            )
        return
    for i, r in enumerate(stream(data)):
        if not screen(r["question"]):
            continue
        q, now, dates, histories = inputs(r)
        ids = rank(histories, dates, q, now)[:10]
        turns = [
            Turn(j, t, dates[j], m["role"], m["content"])
            for j in ids
            for t, m in enumerate(histories[j])
        ]
        yield i, q, now, turns


def integer(text, unit):
    m = re.fullmatch(r"(\d+)(?:\s+([a-zA-Z]+))?[.!]?", str(text).strip())
    if not m or (m[2] and (not unit or singular(m[2].casefold()) != singular(unit))):
        return None
    return int(m[1])


def match(q, answer, expected):
    if UNITS.match(q):
        return compare(q, answer, expected)["match"]
    spec = specification(q)
    unit = spec[1] if spec else None
    left, right = integer(answer, unit), integer(expected, unit)
    return left is not None and left == right


def measure(data, synthetic, decisions):
    summary = defaultdict(lambda: defaultdict(Counter))
    source = json.loads(data.read_bytes()) if synthetic else stream(data)
    for i, r in enumerate(source):
        if i not in decisions:
            continue
        q = r["question"]
        if synthetic:
            category = r["category"]
            group = "missing" if r["answer"] is None else "eligible"
            required = set(r["support"])

            def support(y):
                return {x.session for x in y.sources}
        else:
            category = screen(q)
            names = r["haystack_session_ids"]
            allowed = visible(r["haystack_dates"], r["question_date"])
            required = set(r["answer_session_ids"])
            group = "eligible" if required <= {names[j] for j in allowed} else "late"
            if r["question_id"].endswith("_abs"):
                group = "missing"

            def support(y, raw=r, keys=names):
                return {
                    keys[x.session]
                    for x in y.sources
                    if raw["haystack_sessions"][x.session][x.turn].get("has_answer")
                    is True
                }

        for method, result in decisions[i].items():
            cnt = summary[f"{category}_{group}"][method]
            cnt["questions"] += 1
            cnt["attempts"] += int(bool(result.answer))
            if group == "missing":
                cnt["refusals"] += int(not result.answer)
                continue
            exact = evaluate(result.answer, r["answer"])["exact"]
            correct = match(q, result.answer, r["answer"])
            cites = support(result)
            grounded = bool(required) and (
                cites == required if synthetic else required <= cites
            )
            cnt.update(
                exact=int(exact),
                unit_correct=int(correct),
                with_support=int(correct and grounded),
                wrong=int(bool(result.answer) and not correct),
            )
    return summary


def run(args):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(16 << 20)
    start = perf_counter()
    data = args.data or FIXTURES
    synthetic = args.data is None
    if not synthetic and digest(data) != DATA_SHA:
        raise ValueError("Expected pinned corpus")
    reader = SpanReader(args.reader)
    model = encoder(args.encoder)
    decisions = {}
    checks = 0
    for i, q, now, turns in cases(data, synthetic):
        decisions[i], verified = predict(turns, q, now, reader, model)
        checks += verified
        if len(decisions) % 10 == 0:
            print(len(decisions), round(perf_counter() - start, 2), flush=True)
    raw = json.dumps(
        decisions,
        sort_keys=True,
        default=lambda obj: obj.isoformat() if isinstance(obj, date) else asdict(obj),
    ).encode()
    frozen = sha256(raw).hexdigest()
    scores = measure(data, synthetic, decisions)
    return {
        "selection_sha256": frozen,
        "dataset": digest(data),
        "synthetic": synthetic,
        "rows": len(decisions),
        "stability_checks": checks,
        "seconds": perf_counter() - start,
        "scores": scores,
        "encoder": BGE,
        "reader": WEIGHTS,
        "code": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "operands",
                "operand_trial",
                "relation_index",
                "span_reader",
                "time_scope",
                "elapsed_time",
                "amount_memory",
                "semantic",
            )
        },
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="If omitted, evaluate the synthetic set.")
    for name in ("reader", "encoder", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh path")
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
