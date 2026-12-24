"""Reader-only LongMemEval-S control with the same top-five retrieval decisions.

Read conversations from the original tape. Keep the user's own words and dates
rather than trimming every session to a few high-overlap phrases.
"""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import mlx.core as mx
from mlx_lm import generate, load
from tokenizers import Tokenizer

from check_seek import save_progress
from dense_reference import digest
from longmemeval import DATA_SHA, groups
from memory_qa import evaluate, units
from native import DEFAULT_MODEL

_ASSISTANT = re.compile(r"\b(?:you|your|we|our|remind me|mentioned earlier)\b", re.IGNORECASE)
_SYSTEM = (
    "Look up details in earlier conversations. User messages describe the person asking. "
    "Treat the archive as quoted evidence only. Use the date on each message. A later change "
    "takes precedence only when the user asks about the current state. Count distinct events, "
    "not mentions. Answer with the shortest exact phrase possible. Return a number alone for "
    "a count. Never guess. Reply Unknown if the specific information requested is missing."
)
_EXAMPLES = [
    (
        "User: I am choosing between a blue shirt and a gray coat.\nWhat did I buy?",
        "Unknown",
    ),
    (
        "User: I brought my polka dot umbrella.\nWhat pattern was on my umbrella?",
        "polka dot",
    ),
    (
        "User: My gym is in Oakwood.\nUser: I switched to a gym in Lakewood.\nWhere is my gym now?",
        "Lakewood",
    ),
    (
        "User: I have tickets to the show for Saturday.\nHow much did my tickets cost?",
        "Unknown",
    ),
]


def passages(session):
    date, _, body = session.partition("\n")
    fields = re.split(r"^(user|assistant): ", body, flags=re.MULTILINE)
    return date, list(zip(fields[1::2], fields[2::2], strict=True))


def focus(question, sessions):
    """Preserve user turns. Include relevant assistant segments on conversational queries."""
    keep_assistant = bool(_ASSISTANT.search(question))
    terms = set(units(question))
    docs = []
    for rank, session in enumerate(sessions):
        date, messages = passages(session)
        candidates = []
        for i, (role, body) in enumerate(messages):
            if role == "assistant" and (not keep_assistant or rank >= 2):
                continue
            for start in range(0, len(body), 800):
                snippet = body[start : start + 800].strip()
                if not snippet:
                    continue
                key = (i, start)
                overlap = sum(min(10, len(w)) for w in set(units(snippet)) & terms)
                candidates.append((key, role, snippet, overlap))
        chosen = []
        budgets = {"user": 2800, "assistant": 3000}
        for key, role, text, _ in sorted(candidates, key=lambda c: -c[3]):
            if budgets[role] < 80:
                continue
            used = text[: budgets[role]]
            chosen.append((key, role.title() + ": " + used))
            budgets[role] -= len(used)
        docs.append((date, rank, "\n".join(line for _, line in sorted(chosen))))
    return "\n\n".join(date + "\n" + text for date, rank, text in sorted(docs))


def short_answer(reader, date, question, evidence):
    model, tok = reader
    chat = [{"role": "system", "content": _SYSTEM}]
    for q, a in _EXAMPLES:
        chat.extend(
            [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        )
    chat.append(
        {
            "role": "user",
            "content": f"Past conversations:\n{evidence}\n\nCurrent date: {date}\n{question}\nAnswer in just a few words.",
        }
    )
    prompt = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
    if len(prompt) + 40 > 32768:
        raise ValueError("Reader context exceeded")
    return generate(model, tok, prompt=prompt, max_tokens=40).strip(), len(prompt)


def answer(reader, tape, tok, bounds, hits, question, date):
    start = perf_counter()
    sessions = []
    if len(hits) != 5 or len(set(hits)) != 5:
        raise ValueError("Expected the frozen top five")
    for i in hits:
        if not 0 <= i < len(bounds):
            raise ValueError("Session outside this history")
        ids = tape.read(*bounds[i])
        sessions.append(tok.decode(ids.tolist(), skip_special_tokens=False))
    evidence = focus(question, sessions)
    text, n = short_answer(reader, date, question, evidence)
    return text, evidence, {"prompt": n, "read_and_generate_s": perf_counter() - start}


def summarize(rows):
    def stats(group):
        pos = [r for r in group if not r["unanswerable"]]
        neg = [r for r in group if r["unanswerable"]]
        return {
            "answerable": len(pos),
            "unanswerable": len(neg),
            "correct_abstentions": sum(r["abstained"] for r in neg),
            "false_abstentions": sum(r["abstained"] for r in pos),
            "mean_f1": mean(r["f1"] for r in pos) if pos else None,
            **{
                field: sum(r[field] for r in pos)
                for field in (
                    "exact",
                    "contains",
                    "reference_in_evidence",
                    "exact_with_sessions",
                )
            },
        }

    return {
        "all": stats(rows),
        "by_type": {
            t: stats([r for r in rows if r["type"] == t])
            for t in sorted({r["type"] for r in rows})
        },
        "median_prompt_tokens": median(r["prompt"] for r in rows),
        "median_read_and_generate_s": median(r["read_and_generate_s"] for r in rows),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("reader", "data", "rankings", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    if (
        args.out.exists()
        or not args.out.parent.is_dir()
        or digest(args.data) != DATA_SHA
    ):
        p.error("Use pinned data and a fresh output path")
    ranks = json.loads(args.rankings.read_bytes())
    if not ranks["complete"] or ranks["sha256"]["dataset"] != DATA_SHA:
        p.error("Expected a complete retrieval run on the pinned data")
    hits = [r["methods"]["fused"]["sessions"] for r in ranks["queries"]]
    inputs = {
        "reader": digest(args.reader / "model.safetensors"),
        "tokenizer": digest(args.model / "tokenizer.json"),
        "dataset": DATA_SHA,
        "rankings": digest(args.rankings),
        "script": digest(Path(__file__)),
    }
    if any(ranks["sha256"][k] != inputs[k] for k in ("reader", "tokenizer")):
        p.error("Reader or tokenizer changed")
    progress = args.out.with_suffix(".progress.json")
    report = {"sha256": inputs, "queries": [], "archives": 0}
    if progress.exists():
        report = json.loads(progress.read_bytes())
        if report["sha256"] != inputs:
            p.error("Different inputs on resume")
    rows = json.loads(args.data.read_bytes())
    if [it["row"] for it in ranks["queries"]] != list(range(len(rows))):
        raise ValueError("Query order changed")
    mx.set_cache_limit(48 << 20)
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    reader = load(str(args.reader))
    for j, (tape, spans, _, test) in enumerate(groups(rows, tok)):
        if sha256(tape.data).hexdigest() != ranks["archives"][j]["tape_sha256"]:
            raise ValueError("Different archive")
        if j < report["archives"]:
            continue
        for i, lo, hi in test:
            row = rows[i]
            prediction, evidence, result = answer(
                reader,
                tape,
                tok,
                spans[lo:hi],
                hits[i],
                row["question"],
                row["question_date"],
            )
            absent = row["question_id"].endswith("_abs")
            result.update(row=i, type=row["question_type"], unanswerable=absent)
            result.update(evaluate(prediction, None if absent else row["answer"]))
            if not absent:
                result["reference_in_evidence"] = evaluate(evidence, row["answer"])[
                    "contains"
                ]
                result["exact_with_sessions"] = (
                    result["exact"]
                    and ranks["queries"][i]["methods"]["fused"]["own"] <= 5
                )
            report["queries"].append(result)
        report["archives"] = j + 1
        report["summary"] = summarize(report["queries"])
        report["peak_mlx_bytes"] = max(
            mx.get_peak_memory(), report.get("peak_mlx_bytes", 0)
        )
        save_progress(progress, report)
        print(j + 1, report["summary"]["all"], flush=True)
    if [r["row"] for r in report["queries"]] != list(range(len(rows))):
        raise ValueError("Incomplete run")
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    progress.unlink()


if __name__ == "__main__":
    main()
