"""MemoryAgentBench long-range summarization (infbench_sum) helper.

The infbench_sum subset supplies very long book contexts and asks for a
1000-1200 word plot/character summary.  This module samples evenly spaced
chunks (using the same chunker as the memory layer), asks the public-data-only
Codex CLI for a summary, and runs a simplified combined Codex judge for
fluency, key-point recall and sentence precision.  The combined judge is an
approximation of the benchmark's three separate GPT-4o judge calls, not the
official leaderboard score.

Commands:
    python -m memory.benchmarks.infbench_sum prepare --data-dir DIR --out prepared.jsonl
    python -m memory.benchmarks.infbench_sum generate --in prepared.jsonl --out answers.jsonl --resume
    python -m memory.benchmarks.infbench_sum judge --prepared prepared.jsonl --answers answers.jsonl --out judged.jsonl --resume
    python -m memory.benchmarks.infbench_sum report --judged judged.jsonl --out report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .codex_eval import _parse_json_array, _read_jsonl, _run_codex
from .memoryagentbench import chunk_text, load_mabench_rows


def build_prepared(data_dir, *, chunks_per_book=30):
    rows = load_mabench_rows(data_dir, sources=["infbench_sum"])
    prepared = []
    for entry in rows:
        row = entry["row"]
        meta = row.get("metadata") or {}
        context = row.get("context") or ""
        chunks = chunk_text(context, max_chars=1500, overlap=150)
        n = min(int(chunks_per_book), len(chunks))
        if n <= 0:
            excerpts = []
        elif n == 1:
            excerpts = [chunks[0]]
        else:
            idxs = [round(i * (len(chunks) - 1) / (n - 1)) for i in range(n)]
            excerpts = [chunks[i] for i in idxs]
        prepared.append({
            "id": f"mab-infbench-sum-{entry['row_index']}",
            "benchmark": "memoryagentbench",
            "category": "Long_Range_Understanding",
            "source": "infbench_sum_eng_shots2",
            "question": (row.get("questions") or [""])[0],
            "keypoints": [str(x) for x in (meta.get("keypoints") or [])],
            "reference_summary": ((row.get("answers") or [[]])[0] or [""])[0],
            "context_chars": len(context),
            "total_chunks": len(chunks),
            "excerpts": excerpts,
        })
    return prepared


def summary_prompt(item):
    excerpts = "\n\n---\n\n".join(
        f"[Excerpt {i + 1}]\n{text}" for i, text in enumerate(item["excerpts"])
    )
    return (
        "The excerpts below are sampled evenly from a novel. Write a detailed "
        "plot and character summary of the novel in about 600-800 words, "
        "focusing on the major characters, their relationships, important "
        "events, conflicts and the ending. Use only the provided excerpts and "
        "reasonable inferences from them. Do not mention that the text is "
        "excerpted, do not output headings, and output only the summary.\n\n"
        + excerpts
    )


def judge_prompt(item, summary):
    kps = "\n".join(
        f"{i + 1}. {kp}" for i, kp in enumerate(item.get("keypoints") or [])
    )
    return (
        "You are grading a novel summary. Evaluate three things and return a "
        "JSON array containing ONE object only (no markdown):\n"
        "1. fluency: 1 if coherent, non-repetitive and fluent, else 0.\n"
        "2. supported_keypoints: array of integer key-point numbers whose main "
        "fact is clearly stated or strongly implied by the summary; do not "
        "include key points that are absent or only vague.\n"
        "3. supported_sentences and sentence_count: number of summary sentences "
        "whose main claim is supported by the expert summary, and total summary "
        "sentences.\n"
        "Output format: [{\"fluency\": 1, \"supported_keypoints\": [1, 3], "
        "\"supported_sentences\": 2, \"sentence_count\": 8}]\n\n"
        "Key points:\n" + kps + "\n\nExpert summary:\n"
        + str(item.get("reference_summary") or "") + "\n\nSummary to grade:\n" + summary
    )


def compute_scores(judged, n_keypoints):
    sup = [int(x) for x in (judged.get("supported_keypoints") or [])
           if str(x).isdigit() or isinstance(x, int)]
    sup = sorted(set(x for x in sup if 1 <= x <= n_keypoints))
    recall = len(sup) / n_keypoints if n_keypoints else 0.0
    sc = max(0, int(judged.get("sentence_count") or 0))
    ss = max(0, int(judged.get("supported_sentences") or 0))
    precision = (min(ss, sc) / sc) if sc else 0.0
    fluency = 1 if judged.get("fluency") else 0
    f1 = fluency * (2 * recall * precision / (recall + precision)) if (recall + precision) else 0.0
    return {
        "supported_keypoints": sup,
        "recall_found": len(sup),
        "recall_total": n_keypoints,
        "recall": round(recall, 4),
        "precision_found": min(ss, sc),
        "precision_total": sc,
        "precision": round(precision, 4),
        "fluency": fluency,
        "f1": round(f1, 4),
    }


def cmd_prepare(a):
    prepared = build_prepared(a.data_dir, chunks_per_book=a.chunks_per_book)
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in prepared:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"prepared": len(prepared), "out": str(out),
                      "avg_excerpts": sum(len(r["excerpts"]) for r in prepared) / max(1, len(prepared))}, indent=2))


def cmd_generate(a):
    rows = _read_jsonl(a.input)
    if a.offset:
        rows = rows[a.offset:]
    if a.limit:
        rows = rows[: a.limit]
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in _read_jsonl(out)} if out.exists() and a.resume else set()
    fh = out.open("a", encoding="utf-8")
    total = len(rows)
    for i, item in enumerate(rows, 1):
        if item["id"] in done:
            continue
        try:
            summary = _run_codex(summary_prompt(item), timeout=a.timeout).strip()
        except Exception as exc:
            print(f"[generate] {item['id']} error: {exc}", flush=True)
            continue
        fh.write(json.dumps({"id": item["id"], "summary": summary}, ensure_ascii=False) + "\n")
        fh.flush()
        print(f"[generate] {i}/{total} {item['id']} ({len(summary)} chars)", flush=True)
    fh.close()


def cmd_judge(a):
    prepared = {r["id"]: r for r in _read_jsonl(a.prepared)}
    answers = _read_jsonl(a.answers)
    if a.offset:
        answers = answers[a.offset:]
    if a.limit:
        answers = answers[: a.limit]
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in _read_jsonl(out)} if out.exists() and a.resume else set()
    fh = out.open("a", encoding="utf-8")
    for i, ans in enumerate(answers, 1):
        tid = ans["id"]
        if tid in done or tid not in prepared:
            continue
        item = prepared[tid]
        try:
            raw = _run_codex(judge_prompt(item, ans["summary"]), timeout=a.timeout)
            parsed = _parse_json_array(raw)
            judged = parsed[0] if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict) else json.loads(raw)
        except Exception as exc:
            print(f"[judge] {tid} error: {exc}", flush=True)
            continue
        scores = compute_scores(judged, len(item.get("keypoints") or []))
        fh.write(json.dumps({"id": tid, **scores}, ensure_ascii=False) + "\n")
        fh.flush()
        print(f"[judge] {i}/{len(answers)} {tid} recall={scores['recall']} precision={scores['precision']} flu={scores['fluency']}", flush=True)
    fh.close()


def cmd_report(a):
    rows = _read_jsonl(a.judged)
    def mean(k):
        return round(sum(float(r.get(k, 0)) for r in rows) / len(rows), 4) if rows else 0.0
    summary = {
        "n": len(rows),
        "mean_fluency": mean("fluency"),
        "mean_recall": mean("recall"),
        "mean_precision": mean("precision"),
        "mean_f1": mean("f1"),
        "note": "Simplified combined Codex judge; official MemoryAgentBench uses three GPT-4o judge prompts.",
    }
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("--data-dir", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--chunks-per-book", type=int, default=30)
    pr.set_defaults(func=cmd_prepare)
    ge = sub.add_parser("generate")
    ge.add_argument("--in", dest="input", required=True)
    ge.add_argument("--out", required=True)
    ge.add_argument("--offset", type=int, default=0)
    ge.add_argument("--limit", type=int)
    ge.add_argument("--timeout", type=int, default=360)
    ge.add_argument("--resume", action="store_true")
    ge.set_defaults(func=cmd_generate)
    jg = sub.add_parser("judge")
    jg.add_argument("--prepared", required=True)
    jg.add_argument("--answers", required=True)
    jg.add_argument("--out", required=True)
    jg.add_argument("--offset", type=int, default=0)
    jg.add_argument("--limit", type=int)
    jg.add_argument("--timeout", type=int, default=240)
    jg.add_argument("--resume", action="store_true")
    jg.set_defaults(func=cmd_judge)
    rp = sub.add_parser("report")
    rp.add_argument("--judged", required=True)
    rp.add_argument("--out", default=None)
    rp.set_defaults(func=cmd_report)
    a = p.parse_args(argv)
    a.func(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
