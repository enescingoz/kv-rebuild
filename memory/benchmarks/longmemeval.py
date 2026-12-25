"""LongMemEval-S evidence retrieval evaluation for the memory layer.

LongMemEval-S (Wu et al., 2025) supplies 500 question histories, each with a
haystack of ~50 sessions and labelled answer session ids.  This module loads
the public cleaned release, ingests a subset (optionally balanced by question
type), and measures whether retrieved messages surface the labelled sessions.

Usage:
    python -m memory.benchmarks.longmemeval build --db memory_results/lme.sqlite3 \
        --data /path/to/longmemeval_s_cleaned.json --per-type 20 [--embedder hash]
    python -m memory.benchmarks.longmemeval eval --db memory_results/lme.sqlite3 \
        --data /path/to/longmemeval_s_cleaned.json --per-type 20 --message-k 50
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
from pathlib import Path
from time import perf_counter

from ..index import build_embeddings
from ..retrieve import search
from ..store import MemoryStore

DATE_RE = re.compile(r"(\d{4})/(\d{2})/(\d{2}).*?(\d{2}):(\d{2})")


def parse_lme_date(s):
    if not s:
        return None
    m = DATE_RE.search(str(s))
    if not m:
        return None
    y, mo, d, hh, mm = m.groups()
    return f"{y}-{mo}-{d}T{hh}:{mm}:00Z"


def load_lme(path):
    return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))


def select_rows(rows, per_type=None, max_questions=None):
    if not per_type:
        return rows[: int(max_questions)] if max_questions else rows
    by_type = collections.defaultdict(list)
    for r in rows:
        by_type[r.get("question_type")].append(r)
    out = []
    for t in sorted(by_type):
        out.extend(by_type[t][: int(per_type)])
    if max_questions:
        out = out[: int(max_questions)]
    return out


def ingest_lme(store, rows, data, *, per_type=None, max_questions=None):
    selected = select_rows(rows, per_type=per_type, max_questions=max_questions)
    summary = collections.Counter()
    for r in selected:
        qid = str(r["question_id"])
        project = f"longmemeval/{qid}"
        sid_names = r.get("haystack_session_ids") or []
        dates = r.get("haystack_dates") or []
        sessions = r.get("haystack_sessions") or []
        for i, turns in enumerate(sessions):
            orig_sid = str(sid_names[i]) if i < len(sid_names) else f"s{i}"
            full_sid = f"{project}/{orig_sid}"
            iso = parse_lme_date(dates[i]) if i < len(dates) else None
            store.clear_session(full_sid)
            store.put_session({
                "id": full_sid, "provider": "longmemeval", "project_path": project,
                "started_at": iso, "ended_at": iso, "source": "longmemeval",
                "meta": {"question_id": qid, "haystack_session_id": orig_sid},
            })
            seq = 0
            for turn in turns or []:
                if not isinstance(turn, dict):
                    continue
                role = turn.get("role")
                if role not in ("user", "assistant"):
                    continue
                text = turn.get("content")
                if not isinstance(text, str) or not text.strip():
                    continue
                seq += 1
                store.insert_message(
                    full_sid, seq, role, text, kind="message", ts=iso,
                    project_path=project, source="longmemeval",
                    source_ref=orig_sid,
                    meta={"haystack_session_id": orig_sid},
                )
                summary["messages"] += 1
            summary["sessions"] += 1
        summary["questions"] += 1
        store.conn.commit()
    return {"ingest": dict(summary), "questions": len(selected)}


def _session_map(store, project):
    rows = store.conn.execute(
        "SELECT id, meta FROM sessions WHERE project_path = ?", (project,)
    ).fetchall()
    out = {}
    for r in rows:
        try:
            meta = json.loads(r["meta"] or "{}")
        except Exception:
            meta = {}
        sid = meta.get("haystack_session_id")
        if sid:
            out[r["id"]] = sid
    return out


def evaluate_lme(store, rows, data, *, per_type=None, max_questions=None, message_k=50):
    selected = select_rows(rows, per_type=per_type, max_questions=max_questions)
    records = []
    for r in selected:
        qid = str(r["question_id"])
        project = f"longmemeval/{qid}"
        smap = _session_map(store, project)
        t0 = perf_counter()
        results = search(store, r["question"], top_k=message_k, project=project,
                         max_text_chars=256)
        dt = (perf_counter() - t0) * 1000
        ranked_sessions = []
        seen = set()
        for res in results:
            orig = smap.get(res["session_id"])
            if orig and orig not in seen:
                seen.add(orig)
                ranked_sessions.append(orig)
        answers = [str(x) for x in (r.get("answer_session_ids") or [])]
        ans_set = set(answers)
        ranks = {s: (ranked_sessions.index(s) + 1 if s in ranked_sessions else None) for s in answers}
        row = {
            "question_id": qid, "question_type": r.get("question_type"),
            "answer_sessions": answers, "retrieved_sessions": ranked_sessions[:10],
            "answer_ranks": ranks,
            "recall@5_any": any(v is not None and v <= 5 for v in ranks.values()),
            "recall@10_any": any(v is not None and v <= 10 for v in ranks.values()),
            "recall@5_all": all(v is not None and v <= 5 for v in ranks.values()) if ranks else None,
            "recall@10_all": all(v is not None and v <= 10 for v in ranks.values()) if ranks else None,
            "latency_ms": round(dt, 2),
        }
        records.append(row)

    def summ(rs):
        n = len(rs)
        if not n:
            return {"n": 0}
        return {
            "n": n,
            "any_recall@5": round(sum(bool(x["recall@5_any"]) for x in rs) / n, 4),
            "any_recall@10": round(sum(bool(x["recall@10_any"]) for x in rs) / n, 4),
            "all_recall@5": round(sum(bool(x["recall@5_all"]) for x in rs) / n, 4),
            "all_recall@10": round(sum(bool(x["recall@10_all"]) for x in rs) / n, 4),
            "median_latency_ms": round(statistics.median(x["latency_ms"] for x in rs), 2),
        }

    by_type = collections.defaultdict(list)
    for x in records:
        by_type[str(x["question_type"])].append(x)
    return {
        "summary": {
            "message_k": message_k,
            "overall": summ(records),
            "by_type": {k: summ(v) for k, v in sorted(by_type.items())},
        },
        "records": records,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--db", required=True)
    b.add_argument("--data", required=True)
    b.add_argument("--per-type", type=int, default=20)
    b.add_argument("--max-questions", type=int)
    b.add_argument("--embedder", default="hash", choices=["hash", "bge", "bge-onnx"])
    b.add_argument("--model-path", default=None)
    e = sub.add_parser("eval")
    e.add_argument("--db", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--per-type", type=int, default=20)
    e.add_argument("--max-questions", type=int)
    e.add_argument("--message-k", type=int, default=50)
    e.add_argument("--out")
    a = p.parse_args(argv)
    rows = load_lme(a.data)
    if a.cmd == "build":
        with MemoryStore(a.db) as store:
            out = ingest_lme(store, rows, a.data, per_type=a.per_type, max_questions=a.max_questions)
            idx = build_embeddings(store, embedder=a.embedder, model_path=a.model_path, progress=None)
        print(json.dumps({"ingest": out, "index": idx}, indent=2))
    else:
        with MemoryStore(a.db) as store:
            rep = evaluate_lme(store, rows, a.data, per_type=a.per_type,
                               max_questions=a.max_questions, message_k=a.message_k)
        if a.out:
            Path(a.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
