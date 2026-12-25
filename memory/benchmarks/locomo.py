"""Public LoCoMo evaluation helpers for the memory layer.

LoCoMo (Maharana et al., 2024) contains 10 long multi-session conversations
with 1,986 questions and evidence turn ids.  This module ingests conversations
into the local memory store and measures whether the right evidence turns are
retrieved; it does not publish dataset text.

Usage:
    python -m memory.benchmarks.locomo build --db memory_results/locomo.sqlite3 \
        --data /path/to/locomo10.json
    python -m memory.benchmarks.locomo eval --db memory_results/locomo.sqlite3 \
        --data /path/to/locomo10.json --top-k 10
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

from ..answer import answer_question
from ..index import build_embeddings
from ..retrieve import search
from ..store import MemoryStore

DATE_FORMATS = ["%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y"]
WORD_RE = re.compile(r"[a-z0-9]+")


def token_f1(pred, gold):
    p = WORD_RE.findall(str(pred or "").lower())
    g = WORD_RE.findall(str(gold or "").lower())
    if not p or not g:
        return 0.0
    pc = collections.Counter(p)
    gc = collections.Counter(g)
    same = sum((pc & gc).values())
    if not same:
        return 0.0
    prec = same / len(p)
    rec = same / len(g)
    return round(2 * prec * rec / (prec + rec), 4)


def parse_date(s):
    if not s:
        return None
    s = " ".join(str(s).split())
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass
    return None


def load_locomo(path):
    return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))


def ingest_locomo(store, data, *, limit=None):
    """Replace/load LoCoMo conversations into the store.  Returns counts."""
    summary = collections.Counter()
    samples = data[: int(limit)] if limit else data
    for sample_idx, sample in enumerate(samples):
        sample_id = str(sample.get("sample_id") or f"sample-{sample_idx}")
        sid = f"locomo/{sample_id}"
        conv = sample["conversation"]
        # sessions in numeric order
        nums = sorted(
            int(k.split("_")[1]) for k in conv
            if k.startswith("session_") and k.split("_")[1].isdigit()
            and isinstance(conv.get(k), list)
        )
        for num in nums:
            session_id = f"{sid}/session-{num}"
            store.clear_session(session_id)
            iso = parse_date(conv.get(f"session_{num}_date_time"))
            store.put_session({
                "id": session_id, "provider": "locomo", "project_path": sid,
                "started_at": iso, "ended_at": iso, "source": "locomo",
                "meta": {"session": num, "date_text": conv.get(f"session_{num}_date_time")},
            })
            for seq, turn in enumerate(conv[f"session_{num}"], 1):
                speaker = turn.get("speaker") or "speaker"
                text = f"{speaker}: {turn.get('text', '')}"
                store.insert_message(
                    session_id, seq, "user" if seq % 2 else "assistant", text,
                    kind="message", ts=iso, project_path=sid, source="locomo",
                    source_ref=str(turn.get("dia_id")),
                    meta={"dia_id": turn.get("dia_id"), "speaker": speaker, "sample_id": sample_id},
                )
                summary["messages"] += 1
            summary["sessions"] += 1
        summary["samples"] += 1
        store.conn.commit()
    return dict(summary)


def dia_id_of(store, message_id):
    m = store.message(message_id)
    if not m:
        return None
    try:
        meta = json.loads(m.get("meta") or "{}")
    except Exception:
        meta = {}
    return meta.get("dia_id")


def evidence_ids(evidence):
    out = []
    for e in evidence or []:
        if isinstance(e, str):
            out.append(e)
        else:
            out.append(str(e))
    return out


def evaluate_locomo(store, data, *, top_k=10, answer=False, max_questions=None,
                    context_radius=4, reader="extractive", span_min_margin=5.0):
    records = []
    for sample_idx, sample in enumerate(data):
        sample_id = str(sample.get("sample_id") or f"sample-{sample_idx}")
        sid = f"locomo/{sample_id}"
        for qi, qa in enumerate(sample.get("qa", [])):
            if max_questions and len(records) >= max_questions:
                break
            ev = evidence_ids(qa.get("evidence"))
            question = qa["question"]
            t0 = perf_counter()
            results = search(store, question, top_k=top_k, project=sid, max_text_chars=100000)
            dt = (perf_counter() - t0) * 1000
            got = [dia_id_of(store, r["message_id"]) for r in results]
            got_set = {g for g in got if g}
            ev_set = set(ev)
            hit_any = bool(ev_set & got_set)
            hit_all = ev_set.issubset(got_set) if ev_set else None
            found = len(ev_set & got_set)
            # Contextual view: the MCP evidence pack includes adjacent turns.
            ctx_ids = set(got_set)
            for r in results:
                for nb in store.neighbors(r["message_id"], radius=context_radius):
                    d = dia_id_of(store, nb["id"])
                    if d:
                        ctx_ids.add(d)
            ctx_found = len(ev_set & ctx_ids)
            answerable = qa.get("answer") is not None
            row = {
                "sample": sample_id, "qidx": qi, "question": question,
                "category": qa.get("category"), "evidence": ev,
                "answerable": answerable,
                "got": got, "hit_any": hit_any, "hit_all": hit_all,
                "evidence_recall": round(found / len(ev_set), 3) if ev_set else None,
                "hit_any_context": bool(ev_set & ctx_ids),
                "hit_all_context": ev_set.issubset(ctx_ids) if ev_set else None,
                "evidence_recall_context": round(ctx_found / len(ev_set), 3) if ev_set else None,
                "latency_ms": round(dt, 2),
                "expected": qa.get("answer"),
            }
            if answer:
                t1 = perf_counter()
                ans = answer_question(store, question, top_k=top_k, project=sid,
                                      reader=reader, span_min_margin=span_min_margin,
                                      include_evidence=False)
                row["answer"] = ans["answer"]
                row["refused"] = ans["refused"]
                row["citations"] = ans["citations"]
                row["answer_ms"] = round((perf_counter() - t1) * 1000, 2)
                exp = str(qa.get("answer") or "").strip().lower()
                row["answer_contains_expected"] = bool(answerable and exp) and exp in ans["answer"].lower()
                row["answer_f1"] = token_f1(ans["answer"], qa.get("answer")) if answerable else None
                row["answer_exact"] = (
                    re.sub(r"\s+", " ", ans["answer"].lower()).strip()
                    == re.sub(r"\s+", " ", exp).strip()
                ) if answerable and exp else False
            records.append(row)
    def rates(rows):
        n = len(rows)
        if not n:
            return {"n": 0}
        return {
            "n": n,
            "any_evidence_recall": round(sum(bool(r["hit_any"]) for r in rows) / n, 4),
            "all_evidence_recall": round(sum(bool(r["hit_all"]) for r in rows) / n, 4),
            "mean_evidence_recall": round(
                sum(r["evidence_recall"] or 0 for r in rows) / n, 4
            ),
            "any_evidence_recall_context": round(sum(bool(r["hit_any_context"]) for r in rows) / n, 4),
            "all_evidence_recall_context": round(sum(bool(r["hit_all_context"]) for r in rows) / n, 4),
            "mean_evidence_recall_context": round(
                sum(r["evidence_recall_context"] or 0 for r in rows) / n, 4
            ),
            "median_latency_ms": round(statistics.median(r["latency_ms"] for r in rows), 2),
        }
    by_cat = collections.defaultdict(list)
    for r in records:
        by_cat[str(r["category"])].append(r)
    summary = {
        "top_k": top_k,
        "context_radius": context_radius,
        "overall": rates(records),
        "by_category": {k: rates(v) for k, v in sorted(by_cat.items())},
    }
    if answer:
        ans_rows = [r for r in records if r.get("answerable")]
        un_rows = [r for r in records if not r.get("answerable")]
        summary["answer"] = {
            "answerable_n": len(ans_rows),
            "unanswerable_n": len(un_rows),
            "contains_expected_rate": round(
                sum(bool(r["answer_contains_expected"]) for r in ans_rows) / len(ans_rows), 4
            ) if ans_rows else None,
            "mean_token_f1": round(
                sum(float(r.get("answer_f1") or 0) for r in ans_rows) / len(ans_rows), 4
            ) if ans_rows else None,
            "exact_rate": round(
                sum(bool(r.get("answer_exact")) for r in ans_rows) / len(ans_rows), 4
            ) if ans_rows else None,
            "refused_rate_answerable": round(
                sum(bool(r["refused"]) for r in ans_rows) / len(ans_rows), 4
            ) if ans_rows else None,
            "refused_rate_unanswerable": round(
                sum(bool(r["refused"]) for r in un_rows) / len(un_rows), 4
            ) if un_rows else None,
            "median_answer_ms": round(statistics.median(r["answer_ms"] for r in records), 2) if records else None,
        }
    return {"summary": summary, "records": records}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--db", required=True)
    b.add_argument("--data", required=True)
    b.add_argument("--limit", type=int)
    b.add_argument("--embedder", default="bge", choices=["hash", "bge", "bge-onnx"])
    b.add_argument("--model-path", default=None)
    e = sub.add_parser("eval")
    e.add_argument("--db", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--top-k", type=int, default=10)
    e.add_argument("--answer", action="store_true")
    e.add_argument("--max-questions", type=int)
    e.add_argument("--context-radius", type=int, default=4)
    e.add_argument("--reader", default="extractive", choices=["extractive", "openai", "span"])
    e.add_argument("--span-min-margin", type=float, default=5.0)
    e.add_argument("--out")
    a = p.parse_args(argv)
    data = load_locomo(a.data)
    if a.cmd == "build":
        with MemoryStore(a.db) as store:
            out = ingest_locomo(store, data, limit=a.limit)
            idx = build_embeddings(store, embedder=a.embedder, model_path=a.model_path, progress=None)
        print(json.dumps({"ingest": out, "index": idx}, indent=2))
    else:
        with MemoryStore(a.db) as store:
            rep = evaluate_locomo(store, data, top_k=a.top_k, answer=a.answer,
                                  max_questions=a.max_questions, context_radius=a.context_radius,
                                  reader=a.reader, span_min_margin=a.span_min_margin)
        if a.out:
            Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(rep["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
