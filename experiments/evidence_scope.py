"""Compare the same reader on one predicted session and known relevant sessions.

Only the diagnostic uses labeled sessions. Never deliver an answer string,
session ID, task class or answerability flag to the decoder. Regenerate the
selected text directly from pinned data, without timing or rerunning retrieval.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from tokenizers import Tokenizer

from check_seek import save_progress
from dense_reference import digest
from focused_qa import focus, short_answer, summarize
from longmemeval import DATA_SHA, prepare
from memory_qa import evaluate
from native import DEFAULT_MODEL


def relevant_positions(ids, required):
    """Use one occurrence of each labeled session, preserving history order."""
    pending = set(required)
    selected = []
    for i, key in enumerate(ids):
        if key in pending:
            selected.append(i)
            pending.remove(key)
    if not selected or pending:
        raise ValueError("Missing relevant session")
    return selected


def read(reader, tok, question, date, dates, sessions, positions):
    t = perf_counter()
    if not positions or any(not 0 <= i < len(sessions) for i in positions):
        raise ValueError("Selected session outside history")
    messages = prepare(
        tok, [dates[i] for i in positions], [sessions[i] for i in positions]
    )
    evidence = focus(
        question,
        [tok.decode(ids.tolist(), skip_special_tokens=False) for ids, _ in messages],
    )
    answer, n = short_answer(reader, date, question, evidence)
    return (
        answer,
        evidence,
        {
            "prompt": n,
            "read_and_generate_s": perf_counter() - t,
            "sessions": len(positions),
        },
    )


def run(a):
    ranks = json.loads(a.rankings.read_bytes())
    info = {
        "dataset": digest(a.data),
        "rankings": digest(a.rankings),
        "reader": digest(a.reader / "model.safetensors"),
        "tokenizer": digest(a.model / "tokenizer.json"),
        "script": digest(Path(__file__)),
        "focused": digest(Path(__file__).with_name("focused_qa.py")),
    }
    if (
        info["dataset"] != DATA_SHA
        or not ranks["complete"]
        or any(
            info[k] != ranks["sha256"][k] for k in ("dataset", "reader", "tokenizer")
        )
    ):
        raise ValueError("Input mismatch")
    rows = json.loads(a.data.read_bytes())
    if [r["row"] for r in ranks["queries"]] != list(range(len(rows))):
        raise ValueError("Question order changed")
    out = {"sha256": info, "first": [], "labeled": [], "peak_mlx_bytes": 0}
    path = a.out.with_suffix(".progress.json")
    if path.exists():
        out = json.loads(path.read_bytes())
        if out["sha256"] != info:
            raise ValueError("Checkpoint mismatch")
    mx.set_cache_limit(32 << 20)
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    reader = load(str(a.reader))
    t = perf_counter()
    # Complete every blind prediction before looking up evidence labels.
    for mode in ("first", "labeled"):
        done = {r["row"] for r in out[mode]}
        for i, row in enumerate(rows):
            if i in done:
                continue
            missing = row["question_id"].endswith("_abs")
            fused = ranks["queries"][i]["methods"]["fused"]
            if mode == "first":
                positions = fused["sessions"][:1]
            elif missing:
                continue
            else:
                positions = relevant_positions(
                    row["haystack_session_ids"], row["answer_session_ids"]
                )
            answer, evidence, result = read(
                reader,
                tok,
                row["question"],
                row["question_date"],
                row["haystack_dates"],
                row["haystack_sessions"],
                positions,
            )
            result.update(row=i, type=row["question_type"], unanswerable=missing)
            result.update(evaluate(answer, None if missing else row["answer"]))
            if not missing:
                result["reference_in_evidence"] = evaluate(evidence, row["answer"])[
                    "contains"
                ]
                result["exact_with_sessions"] = result["exact"] and (
                    mode == "labeled" or fused["own"] == 1
                )
            out[mode].append(result)
            if len(out[mode]) % 25 == 0:
                out["peak_mlx_bytes"] = max(mx.get_peak_memory(), out["peak_mlx_bytes"])
                save_progress(path, out)
                print(mode, len(out[mode]), round(perf_counter() - t, 2), flush=True)
        if len(out[mode]) != sum(
            mode == "first" or not r["question_id"].endswith("_abs") for r in rows
        ):
            raise ValueError("Incomplete benchmark")
        out[mode + "_summary"] = summarize(out[mode])
        print(mode, out[mode + "_summary"]["all"], flush=True)
    out["peak_mlx_bytes"] = max(mx.get_peak_memory(), out["peak_mlx_bytes"])
    with a.out.open("x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    path.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("reader", "data", "rankings", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Choose a fresh output file")
    run(args)
