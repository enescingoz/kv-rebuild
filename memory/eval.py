"""Small reproducible evaluation harness for the memory layer.

Suite JSONL rows:
  {"id": "q1", "question": "...", "expected": "123456",
   "evidence": "123456", "answerable": true,
   "filters": {"project": "...", "as_of": "...", "since": "...", "until": "...",
               "role": "...", "session_id": "..."}}

``expected`` may be a string or list of acceptable substrings; ``evidence`` is
an optional substring expected in the retrieved evidence.  ``answerable`` false
means the correct behaviour is a refusal.  This harness measures retrieval
recall@k, exact substring answer accuracy, correct refusal, false refusal,
citation presence/support and latency.  It is intentionally simple and can be
extended with an LLM judge for free-form answers.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from time import perf_counter

from .answer import answer_question
from .retrieve import search
from .store import MemoryStore


def _norm(s):
    return re.sub(r"\s+", " ", str(s).casefold()).strip()


def _as_list(v):
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    return [str(x) for x in v]


def load_suite(path):
    rows = []
    with open(Path(path).expanduser(), "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            d = json.loads(line)
            d.setdefault("id", f"row-{lineno}")
            rows.append(d)
    return rows


def evaluate(store, suite, *, top_k=8, reader="extractive", max_text_chars=100000):
    rows = load_suite(suite) if not isinstance(suite, list) else suite
    records = []
    for item in rows:
        filters = item.get("filters") or {}
        flt = {k: filters.get(k) for k in ("project", "session_id", "as_of", "since", "until", "role")}
        answerable = bool(item.get("answerable", True))
        t0 = perf_counter()
        results = search(store, item["question"], top_k=top_k, max_text_chars=max_text_chars, **flt)
        t_search = (perf_counter() - t0) * 1000
        t0 = perf_counter()
        out = answer_question(
            store, item["question"], reader=reader, top_k=top_k,
            include_evidence=False, **flt,
            force_reader=False,
        )
        t_ans = (perf_counter() - t0) * 1000
        ev_needles = _as_list(item.get("evidence"))
        if not ev_needles:
            ev_needles = _as_list(item.get("expected"))
        ev_needles_n = [_norm(x) for x in ev_needles if x is not None]
        retrieved_texts = []
        context_texts = []
        seen_nb = set()
        for r in results:
            m = store.reopen(r["message_id"])
            retrieved_texts.append(_norm(m["text"]))
            context_texts.append(_norm(m["text"]))
            for nb in store.neighbors(r["message_id"], radius=2):
                if nb["id"] not in seen_nb:
                    seen_nb.add(nb["id"])
                    context_texts.append(_norm(nb["text"]))
        recall_hit = None
        recall_hit_context = None
        if answerable and ev_needles_n:
            recall_hit = any(any(n in t for n in ev_needles_n) for t in retrieved_texts)
            recall_hit_context = any(any(n in t for n in ev_needles_n) for t in context_texts)
        expected = _as_list(item.get("expected"))
        exp_n = [_norm(x) for x in expected if x is not None]
        if answerable:
            answered = (not out["refused"]) and bool(exp_n) and any(
                e in _norm(out["answer"]) for e in exp_n
            )
            correct = bool(answered)
            correct_refusal = None
            false_refusal = bool(out["refused"])
        else:
            correct = None
            correct_refusal = bool(out["refused"])
            false_refusal = None
        cited_texts = []
        for mid in out["citations"]:
            try:
                cited_texts.append(_norm(store.reopen(mid)["text"]))
            except Exception:
                pass
        citation_present = bool(out["citations"]) if not out["refused"] else None
        citation_support = None
        if not out["refused"] and ev_needles_n:
            citation_support = any(any(n in t for n in ev_needles_n) for t in cited_texts)
        records.append({
            "id": item.get("id"),
            "question": item["question"],
            "answerable": answerable,
            "refused": out["refused"],
            "answer": out["answer"],
            "citations": out["citations"],
            "support": out.get("support"),
            "recall_hit": recall_hit,
            "recall_hit_context": recall_hit_context,
            "correct": correct,
            "correct_refusal": correct_refusal,
            "false_refusal": false_refusal,
            "citation_present": citation_present,
            "citation_support": citation_support,
            "search_ms": round(t_search, 2),
            "answer_ms": round(t_ans, 2),
        })
    ans = [r for r in records if r["answerable"]]
    unans = [r for r in records if not r["answerable"]]
    recall_rows = [r for r in ans if r["recall_hit"] is not None]
    summary = {
        "n": len(records),
        "answerable": len(ans),
        "unanswerable": len(unans),
        "recall_at_k": round(sum(bool(r["recall_hit"]) for r in recall_rows) / len(recall_rows), 4) if recall_rows else None,
        "recall_at_k_context": round(
            sum(bool(r["recall_hit_context"]) for r in recall_rows) / len(recall_rows), 4
        ) if recall_rows else None,
        "answer_accuracy": round(sum(bool(r["correct"]) for r in ans) / len(ans), 4) if ans else None,
        "correct_refusal_rate": round(sum(bool(r["correct_refusal"]) for r in unans) / len(unans), 4) if unans else None,
        "false_refusal_rate": round(sum(bool(r["false_refusal"]) for r in ans) / len(ans), 4) if ans else None,
        "citation_present_rate": round(
            sum(bool(r["citation_present"]) for r in ans if not r["refused"]) /
            max(1, sum(1 for r in ans if not r["refused"])), 4
        ),
        "citation_support_rate": round(
            sum(bool(r["citation_support"]) for r in ans if r["citation_support"] is not None) /
            max(1, sum(1 for r in ans if r["citation_support"] is not None)), 4
        ) if any(r["citation_support"] is not None for r in ans) else None,
        "median_search_ms": round(statistics.median(r["search_ms"] for r in records), 2) if records else None,
        "median_answer_ms": round(statistics.median(r["answer_ms"] for r in records), 2) if records else None,
    }
    return {"summary": summary, "records": records}


def evaluate_path(db, suite, **kwargs):
    with MemoryStore(db) as store:
        return evaluate(store, suite, **kwargs)
