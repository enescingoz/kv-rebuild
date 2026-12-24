"""Test a deterministic calendar over each user's own time-eligible conversations."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from unicodedata import normalize

from contrast_memory_eval import digest, stream
from duration_score import compare
from elapsed_time import UNITS
from elapsed_trial import group, summary
from turn_calendar import ask, timestamp


def archive(tok, dates, sessions, current):
    from cone import Tape
    from longmemeval import prepare

    if len(dates) != len(sessions):
        raise ValueError("Incomplete session dates")
    visible = [
        i for i, stamp in enumerate(dates) if timestamp(stamp) <= timestamp(current)
    ]
    if not visible:
        return None
    dates = [dates[i] for i in visible]
    sessions = [sessions[i] for i in visible]
    docs = prepare(tok, dates, sessions)
    offset = 0
    spans = []
    for ids, _ in docs:
        spans.append((offset, offset + len(ids)))
        offset += len(ids)
    tape = Tape.build(ids for ids, _ in docs)
    return tape, spans, dates, sessions, visible


def evaluate(tok, i, row, baseline):
    question, current = row["question"], row["question_date"]
    sessions = [
        [{"role": m["role"], "content": m["content"]} for m in s]
        for s in row["haystack_sessions"]
    ]
    data = archive(tok, row["haystack_dates"], sessions, current)
    excluded = len(sessions)
    size = 0
    response = None
    start = perf_counter()
    if data:
        tape, spans, dates, bodies, visible = data
        excluded -= len(visible)
        size = tape.size
        response = ask(tape, tok, spans, dates, bodies, question, current)
    duration = perf_counter() - start
    # Only the evaluator below can read answer labels, prior answers or evidence labels.
    missing = row["question_id"].endswith("_abs")
    if (
        baseline["row"] != i
        or baseline["unanswerable"] != missing
        or baseline["split"] != group(question)
    ):
        raise ValueError("Wrong row")
    result = {
        "row": i,
        "split": group(question),
        "unanswerable": missing,
        "excluded": excluded,
        "tokens": size,
        "tape_sha256": sha256(tape.data).hexdigest() if data else None,
        "seconds": duration,
        "before": baseline["before"],
        "after": baseline["before"],
        "used": response is not None,
        "citations": [],
    }
    if response:
        text, sources = response
        cited = set()
        marked = set()
        for src in sources:
            index = visible[src.session]
            m = row["haystack_sessions"][index][src.turn]
            a, b = src.chars
            if m["role"] != "user" or normalize("NFC", m["content"])[a:b] != src.quote:
                raise ValueError("Wrong source occurrence")
            lo, hi = spans[src.session]
            for (p, q), excerpt in (
                (src.span, src.quote),
                (src.header, dates[src.session]),
            ):
                if not lo <= p < q <= hi or excerpt not in tok.decode(
                    tape.read(p, q).tolist(), skip_special_tokens=False
                ):
                    raise ValueError("Source outside supplied session")
            cited.add(row["haystack_session_ids"][index])
            if m.get("has_answer") is True:
                marked.add(row["haystack_session_ids"][index])
            result["citations"].append(
                {
                    "session": index,
                    "turn": src.turn,
                    "span": src.span,
                    "header": src.header,
                }
            )
        need = set(row["answer_session_ids"])
        result["complete"] = not missing and bool(need) and need <= cited
        result["marked"] = not missing and bool(need) and need <= marked
        result["after"] = (
            not missing and compare(question, text, row["answer"])["match"]
        )
    return result


def run(a):
    import mlx.core as mx
    from tokenizers import Tokenizer

    from longmemeval import DATA_SHA

    mx.set_default_device(mx.cpu)
    ref = json.loads(a.baseline.read_bytes())
    original = json.loads(a.layout.read_bytes())
    if (
        digest(a.data) != DATA_SHA
        or ref["dataset"] != DATA_SHA
        or original["sha256"]["dataset"] != DATA_SHA
        or digest(a.tokenizer) != original["sha256"]["tokenizer"]
    ):
        raise ValueError("Check pinned inputs")
    tok = Tokenizer.from_file(str(a.tokenizer))
    queries = []
    for i, row in enumerate(stream(a.data)):
        if not UNITS.match(row["question"]):
            continue
        queries.append(evaluate(tok, i, row, ref["queries"][len(queries)]))
        if len(queries) % 10 == 0:
            print(len(queries), flush=True)
    if len(queries) != len(ref["queries"]) or len(queries) != 65:
        raise ValueError("Expected the complete duration subset")
    return {
        "sha256": {
            k: digest(getattr(a, k))
            for k in ("data", "tokenizer", "baseline", "layout")
        },
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "turn_trial",
                "turn_calendar",
                "elapsed_time",
                "dated_evidence",
                "longmemeval",
                "duration_score",
            )
        },
        "summary": summary(queries),
        "routed_correct": sum(x["used"] and x["after"] for x in queries),
        "routed_marked": sum(x.get("marked", False) for x in queries),
        "routed_complete": sum(x.get("complete", False) for x in queries),
        "verified_quotes": sum(len(x["citations"]) for x in queries),
        "future_sessions": sum(x["excluded"] for x in queries),
        "median_answered_s": median(x["seconds"] for x in queries if x["used"]),
        "queries": queries,
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "tokenizer", "baseline", "layout", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Use a fresh path")
    report = run(a)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(
        {k: v for k, v in report.items() if k not in ("queries", "scripts", "sha256")}
    )
