"""Select numeric spans without labels and audit what they can express."""

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import perf_counter
from unicodedata import normalize

from amount_memory import SCREEN, WORDS
from contrast_memory_eval import digest, stream
from elapsed_time import terms
from longmemeval import DATA_SHA
from memory_qa import units
from time_check import checked_pack
from turn_calendar import timestamp

NUMBER = re.compile(
    r"(?<![\w+$/%:-])(?<!\d[.,])(?:\d{1,3}(?:,\d{3})+|\d{1,7}|"
    + "|".join(WORDS)
    + r")(?![\w%/:-]|[.,]\d)",
    re.IGNORECASE,
)
UNIT_STOP = {
    "different",
    "total",
    "distinct",
    "currently",
    "overall",
    "other",
    "additional",
    "more",
    "unique",
}
CALENDAR = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Pointer:
    record: int
    start: int
    end: int


def integer(text):
    word = text.casefold().replace(",", "")
    return int(word) if word.isdigit() else WORDS.index(word)


def operands(case, limit=10):
    """Order by topic and local unit match. Keep offsets into the exact source."""
    question = case["question"].casefold()
    match = SCREEN.search(question)
    if not match:
        return []
    target = terms(question) - UNIT_STOP
    head = re.split(
        r"\b(?:have|do|did|are|were|that|had|in|of|on)\b", question[match.end() :]
    )[0]
    nouns = terms(head) - UNIT_STOP
    cutoff = timestamp(case["date"])
    ranked = []
    for i, row in enumerate(case["records"]):
        if row["session"] not in case["hits"] or timestamp(row["date"]) > cutoff:
            raise ValueError("Out-of-scope record")
        if row["role"] != "user":
            continue
        text = row["text"]
        for sentence in re.finditer(r"[^\n.!?]+[.!?]?", text):
            body = sentence[0]
            overlap = terms(body) & target
            if not overlap or body.endswith("?"):
                continue
            for m in NUMBER.finditer(body):
                n = integer(m[0])
                a = sentence.start() + m.start()
                b = a + len(m[0])
                original = NUMBER.match(text, a)
                if (
                    1900 <= n <= 2100
                    or CALENDAR.search(body[: m.start()])
                    or not original
                    or original.end() != b
                ):
                    continue
                local = terms(" ".join(body[m.end() :].split()[:3]))
                # A match on the object immediately after the number beats distant overlap.
                weight = (
                    10 * len(local & nouns) + 3 * len(overlap & nouns) + len(overlap)
                )
                ranked.append((-weight, i, a, b))
    return [Pointer(i, a, b) for _, i, a, b in sorted(ranked)[:limit]]


def events(case, limit=10):
    """Keep full user excerpts, including events without explicit counts."""
    topics = terms(case["question"]) - UNIT_STOP
    ranking = []
    for i, row in enumerate(case["records"]):
        if row["session"] not in case["hits"] or timestamp(row["date"]) > timestamp(
            case["date"]
        ):
            raise ValueError("Out-of-scope record")
        if row["role"] != "user":
            continue
        common = terms(row["text"]) & topics
        if common:
            ranking.append((-sum(len(t) for t in common), i))
    return [i for _, i in sorted(ranking)[:limit]]


def direct(case, table):
    """One explicit, consistent noun phrase. This is a heuristic subject to evaluation."""
    question = case["question"].lower()
    if not re.search(r"\bhow many\b", question):
        return None
    head = re.split(
        r"\b(?:have|do|did|are|were|that|had|in|of|on)\b",
        question.split("how many", 1)[1],
    )[0]
    nouns = terms(head) - UNIT_STOP
    matches = []
    for j, ref in enumerate(table):
        rec = case["records"][ref.record]
        tail = rec["text"][ref.end :]
        if nouns and nouns <= terms(" ".join(tail.split()[: len(nouns) + 1])):
            matches.append((execute(case, table, "read", [j]), ref.record))
    if len({x for x, _ in matches}) == 1:
        return matches[0]
    return None


def execute(case, table, op, indices):
    """Only pointers from an independently rebuilt table can supply operands."""
    if op not in ("read", "sum", "difference") or type(indices) is not list:
        raise ValueError("Unknown operation")
    if not 1 <= len(indices) <= 4 or any(
        type(i) is not int or not 0 <= i < len(table) for i in indices
    ):
        raise ValueError("Invalid operands")
    if (
        (op == "read" and len(indices) != 1)
        or (op == "difference" and len(indices) != 2)
        or (op == "sum" and len(indices) < 2)
    ):
        raise ValueError("Wrong arity")
    values = []
    records = set()
    for j in indices:
        ref = table[j]
        if not 0 <= ref.record < len(case["records"]) or ref.start < 0:
            raise ValueError("Invalid pointer")
        rec = case["records"][ref.record]
        key = (rec["session"], rec["turn"])
        if (
            key in records
            or rec["role"] != "user"
            or rec["session"] not in case["hits"]
            or timestamp(rec["date"]) > timestamp(case["date"])
        ):
            raise ValueError("Duplicate or unauthorized turn")
        m = NUMBER.match(rec["text"], ref.start)
        if not m or m.end() != ref.end:
            raise ValueError("Mismatched operand")
        values.append(integer(m[0]))
        records.add(key)
    return values[0] - values[1] if op == "difference" else sum(values)


def proposals(case, table):
    """Diagnostic set. No way to choose the right operation is assumed."""
    for i in range(len(table)):
        yield "read", [i], execute(case, table, "read", [i])
    for i, j in combinations(range(len(table)), 2):
        left, right = (case["records"][table[k].record] for k in (i, j))
        if (left["session"], left["turn"]) == (right["session"], right["turn"]):
            continue
        yield "sum", [i, j], execute(case, table, "sum", [i, j])
        yield "difference", [i, j], abs(execute(case, table, "difference", [i, j]))


def run(args):
    start = perf_counter()
    if digest(args.data) != DATA_SHA:
        raise ValueError("Unexpected dataset")
    samples = checked_pack(args.pack, args.manifest)["samples"]
    tables = {
        i: operands(case)
        for i, case in enumerate(samples)
        if SCREEN.search(case["question"])
    }
    turns = {i: events(samples[i]) for i in tables}
    selected = {i: direct(samples[i], v) for i, v in tables.items()}
    frozen = sha256(
        json.dumps(
            {i: [asdict(r) for r in table] for i, table in tables.items()},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    counts = Counter()
    rows = []
    for i, row in enumerate(stream(args.data)):
        if i not in tables:
            continue
        case, table = samples[i], tables[i]
        if row["question"] != case["question"] or row["question_date"] != case["date"]:
            raise ValueError("Out-of-order pack")
        required = set(row["answer_session_ids"])
        names = row["haystack_session_ids"]
        marked = set()
        for j, r in enumerate(case["records"]):
            m = row["haystack_sessions"][r["session"]][r["turn"]]
            if (
                r["text"] not in normalize("NFC", m["content"])
                or r["role"] != m["role"]
                or r["date"] != row["haystack_dates"][r["session"]]
            ):
                raise ValueError("Mismatched evidence")
            if m.get("has_answer") is True:
                marked.add(j)

        def covers(records, required=required, names=names, case=case, marked=marked):
            return required <= {
                names[case["records"][j]["session"]]
                for j in marked.intersection(records)
            }

        if row["question_id"].endswith("_abs"):
            counts["missing"] += 1
            counts["direct_missing_guesses"] += selected[i] is not None
            counts["missing_with_numbers"] += bool(table)
            continue
        counts["answerable"] += 1
        counts["all_marked_in_pack"] += covers(marked)
        counts["any_number"] += bool(table)
        counts["all_marked_in_table"] += covers(r.record for r in table)
        counts["all_marked_in_topics"] += covers(turns[i])
        counts["all_marked_in_union"] += covers([*turns[i], *(r.record for r in table)])
        counts["pack_chars"] += sum(len(r["text"]) for r in case["records"])
        counts["union_chars"] += sum(
            len(case["records"][j]["text"])
            for j in set(turns[i]) | {r.record for r in table}
        )
        answer = units(row["answer"])
        if selected[i] is not None:
            x, record = selected[i]
            counts["direct_attempts"] += 1
            counts["direct_exact"] += answer == [str(x)]
            counts["direct_exact_and_marked"] += answer == [str(x)] and covers([record])
        if len(answer) != 1 or not answer[0].isdigit():
            continue
        counts["integer_label"] += 1
        gold = int(answer[0])
        single = set()
        pair = set()
        supported = set()
        for op, indices, value in proposals(case, table):
            (single if op == "read" else pair).add(value)
            if covers([table[j].record for j in indices]):
                supported.add(value)
        top = execute(case, table, "read", [0]) if table else None
        counts["top_number_exact"] += top == gold
        counts["top_exact_and_marked"] += top == gold and covers([table[0].record])
        rows.append((gold, single, single | pair, supported))
    # Fractional hit counts over every non-identity cyclic shift of the labels.
    for k, name in enumerate(("single", "one_or_two", "marked_one_or_two"), 1):
        counts[name] = sum(row[0] in row[k] for row in rows)
        counts[name + "_shuffled_mean"] = sum(
            other[0] in row[k]
            for i, row in enumerate(rows)
            for j, other in enumerate(rows)
            if i != j
        ) / max(1, len(rows) - 1)
    return {
        "pack_sha256": digest(args.pack),
        "data_sha256": DATA_SHA,
        "script_sha256": digest(Path(__file__)),
        "pointers_sha256": frozen,
        "screened": len(tables),
        "scores": dict(counts),
        "seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "pack", "manifest", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    result_args = p.parse_args()
    result = run(result_args)
    print(result["scores"])
    with result_args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
