"""MemoryAgentBench evaluation helpers for the memory layer.

MemoryAgentBench (Hu et al., 2025) supplies long contexts as incrementally
ingested memory plus multiple questions per context.  This module ingests the
public parquet release into the local memory store, builds retrieval evidence
packs, optionally asks a strong reader through the public-data-only Codex
helper, and computes the benchmark's deterministic answer metrics.

Supported here are the retrieval/answerable subsets that exercise the memory
layer directly: accurate retrieval (RULER QA, EventQA), conflict resolution
(FactConsolidation), in-context learning, detective QA, and recsys_redial
movie recommendation (with an optional entity2id map for recall@k). The
free-form summarization subset (``infbench_sum``) needs a different
map-reduce/judge pipeline and is not prepared by default. The
``longmemeval_s*`` rows store serialized sessions in ``context``; evaluate
those from the dedicated ``longmemeval`` harness (as done for the full 500) or
map their question ids, rather than chunking the serialized context string.

Usage:
    python -m memory.benchmarks.memoryagentbench ingest --data-dir DIR --db DB \
        --sources ruler_qa,eventqa_full,factconsolidation,icl_banking77,detective_qa
    python -m memory.benchmarks.memoryagentbench prepare --db DB --data-dir DIR \
        --sources ruler_qa --out prepared.jsonl
    python -m memory.benchmarks.memoryagentbench answer \
        --in prepared.jsonl --out answers.jsonl --batch-size 10 --resume
    python -m memory.benchmarks.memoryagentbench report \
        --prepared prepared.jsonl --answers answers.jsonl --out report.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
import string
from pathlib import Path

from .codex_eval import _parse_json_array, _read_jsonl, _run_codex
from ..index import build_embeddings
from ..retrieve import search
from ..store import MemoryStore

PARQUET_FILES = {
    "Accurate_Retrieval": "Accurate_Retrieval-00000-of-00001.parquet",
    "Conflict_Resolution": "Conflict_Resolution-00000-of-00001.parquet",
    "Long_Range_Understanding": "Long_Range_Understanding-00000-of-00001.parquet",
    "Test_Time_Learning": "Test_Time_Learning-00000-of-00001.parquet",
}
UNSUPPORTED_SOURCES = ("infbench_sum", "longmemeval_s*")


# ---------------------------------------------------------------------------
# loading and task flattening


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-") or "ctx"


def load_mabench_rows(data_dir, *, sources=None):
    """Yield flattened context rows from the public parquet files.

    ``sources`` is an optional list of prefixes matched against
    ``metadata['source']``.  Ordering is stable (category, row index).
    """
    try:
        import pyarrow.parquet as pq
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("pyarrow is required to read MemoryAgentBench parquet files") from exc

    root = Path(data_dir).expanduser()
    prefixes = [str(x) for x in sources] if sources else None
    rows = []
    for category in sorted(PARQUET_FILES):
        path = root / PARQUET_FILES[category]
        if not path.exists():
            continue
        for row_index, row in enumerate(pq.read_table(path).to_pylist()):
            meta = row.get("metadata") or {}
            source = str(meta.get("source") or "")
            if prefixes and not any(source.startswith(p) for p in prefixes):
                continue
            rows.append({
                "category": category,
                "source": source,
                "row_index": row_index,
                "row": row,
            })
    return rows


def task_id(source, row_index, qidx):
    return f"mab-{_slug(source)}-{row_index}-{qidx}"


def row_project(category, source, row_index):
    return f"memoryagentbench/{category}/{_slug(source)}/{row_index}"


def _flatten_answers(value):
    out = []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        for item in value:
            out.extend(_flatten_answers(item))
    elif value is not None:
        out.append(str(value))
    # preserve order, drop exact duplicates
    seen, clean = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            clean.append(x)
    return clean


# ---------------------------------------------------------------------------
# context splitting and ingestion


def chunk_text(text, max_chars=1500, overlap=150):
    """Split long raw context into overlapping paragraph/sentence chunks."""
    text = str(text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks, start = [], 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            floor = start + max_chars // 2
            candidates = []
            for sep in ("\n\n", "\n", ". ", "? ", "! "):
                pos = text.rfind(sep, floor, end)
                if pos != -1:
                    candidates.append((pos + len(sep), sep))
            if candidates:
                end = max(candidates, key=lambda x: x[0])[0]
            elif text[end - 1 : end].isalnum() and text[end : end + 1].isalnum():
                space = text.rfind(" ", floor, end)
                if space != -1:
                    end = space + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def split_facts(context):
    """Split a FactConsolidation pool into individual numbered facts."""
    facts = []
    for line in str(context or "").splitlines():
        line = line.strip()
        if re.match(r"^\d+\.\s+", line):
            facts.append(line)
    if len(facts) >= 10:
        return facts
    return chunk_text(context, max_chars=1200, overlap=100)


def split_icl_examples(context):
    """Split an in-context-learning pool into labeled examples."""
    entries = []
    for block in re.split(r"\n\s*\n", str(context or "")):
        block = block.strip()
        if block and re.search(r"\blabel\s*:\s*\d+\b", block, flags=re.I):
            entries.append(block)
    if len(entries) >= 10:
        return entries
    return chunk_text(context, max_chars=1200, overlap=100)


def split_context(source, context):
    if source.startswith("factconsolidation"):
        return split_facts(context)
    if source.startswith("icl_"):
        return split_icl_examples(context)
    return chunk_text(context)


def ingest_mabench(store, rows, *, embedder="hash", progress=True):
    """Ingest selected MemoryAgentBench contexts into the memory store."""
    summary = collections.Counter()
    summary["rows"] = 0
    for entry in rows:
        source, row = entry["source"], entry["row"]
        project = row_project(entry["category"], source, entry["row_index"])
        session_id = f"{project}/context"
        chunks = split_context(source, row.get("context") or "")
        store.clear_session(session_id)
        store.put_session({
            "id": session_id, "provider": "memoryagentbench",
            "project_path": project, "started_at": None, "ended_at": None,
            "source": "memoryagentbench",
            "meta": {"category": entry["category"], "source": source,
                     "row_index": entry["row_index"]},
        })
        for seq, chunk in enumerate(chunks, 1):
            store.insert_message(
                session_id, seq, "document", chunk, kind="document",
                project_path=project, source="memoryagentbench",
                source_ref=str(seq),
            )
        store.conn.commit()
        summary["rows"] += 1
        summary["chunks"] += len(chunks)
        summary["chars"] += sum(len(c) for c in chunks)
        if progress:
            print(f"[ingest] {source} row {entry['row_index']}: {len(chunks)} chunks",
                  flush=True)
    if embedder:
        idx = build_embeddings(store, embedder=embedder, progress=None)
        summary.update({k: v for k, v in idx.items() if isinstance(v, (int, float))})
    return dict(summary)


# ---------------------------------------------------------------------------
# evidence preparation


def _row_search_items(store, row, category, row_index, source,
                      *, context_top_k=15, context_evidence_chars=14000):
    project = row_project(category, source, row_index)
    questions = row.get("questions") or []
    answers = row.get("answers") or []
    meta = row.get("metadata") or {}
    items = []
    if source.startswith("factconsolidation"):
        kind, kind_hint = "fact", "Use the newest fact (largest serial number) when facts conflict."
    elif source.startswith("icl_"):
        kind, kind_hint = "icl", "Infer the numeric label from the labeled examples."
    elif source.startswith("eventqa"):
        kind, kind_hint = "eventqa", "Choose the next event from the question's candidate list."
    elif source.startswith("detective"):
        kind, kind_hint = "choice", "Choose the best multiple-choice option."
    elif source.startswith("recsys_redial"):
        kind, kind_hint = (
            "recsys",
            "Recommend 20 movie titles the user is likely to enjoy next based on "
            "the conversation and retrieved dialogues. Return the 20 titles as a "
            "comma-separated string, most likely first, with no other text.",
        )
    else:
        kind, kind_hint = "qa", "Answer concisely using the retrieved evidence."
    for qidx, question in enumerate(questions):
        ref = _flatten_answers(answers[qidx]) if qidx < len(answers) else []
        if source.startswith("factconsolidation"):
            res = search(store, question, top_k=60, project=project, max_text_chars=600)
            def serial_key(item):
                m = re.match(r"^(\d+)\.", item["text"])
                return int(m.group(1)) if m else -1
            res = sorted(res, key=lambda x: -serial_key(x))
            ev = [{"id": str(r["message_id"]), "role": r.get("role"),
                   "date": r.get("ts"), "text": r["text"][:600]} for r in res]
        elif source.startswith("icl_"):
            res = search(store, question, top_k=24, project=project, max_text_chars=500)
            ev = [{"id": str(r["message_id"]), "role": r.get("role"),
                   "date": r.get("ts"), "text": r["text"][:500]} for r in res]
        elif source.startswith("recsys_redial"):
            res = search(store, question, top_k=10, project=project, max_text_chars=1600)
            ev, used = [], 0
            for r in res:
                room = 9000 - used
                if room < 120:
                    break
                text = str(r.get("text") or "")
                if len(text) > room:
                    text = text[: max(0, room - 24)] + " [...]"
                ev.append({"id": str(r["message_id"]), "role": r.get("role"),
                           "date": r.get("ts"), "text": text})
                used += len(text)
        else:
            # Context documents are independent chunks; spending the budget on
            # more top-ranked chunks gives better multi-hop coverage than
            # spending it on adjacent neighbours.
            res = search(store, question, top_k=context_top_k, project=project,
                         max_text_chars=1600)
            ev, used = [], 0
            for r in res:
                room = context_evidence_chars - used
                if room < 120:
                    break
                text = str(r.get("text") or "")
                if len(text) > room:
                    text = text[: max(0, room - 24)] + " [...]"
                ev.append({"id": str(r["message_id"]), "role": r.get("role"),
                           "date": r.get("ts"), "text": text})
                used += len(text)
        items.append({
            "id": task_id(source, row_index, qidx),
            "benchmark": "memoryagentbench",
            "category": category,
            "source": source,
            "kind": kind,
            "hint": kind_hint,
            "question": question,
            "reference": ref,
            "evidence": ev,
            "meta": {
                "question_types": (meta.get("question_types") or [None] * (qidx + 1))[qidx]
                if meta.get("question_types") else None,
                "qa_pair_id": (meta.get("qa_pair_ids") or [None] * (qidx + 1))[qidx]
                if meta.get("qa_pair_ids") else None,
            },
        })
    return items


def cmd_prepare(a):
    rows = load_mabench_rows(a.data_dir, sources=a.sources)
    out_rows = []
    with MemoryStore(a.db) as store:
        for entry in rows:
            source = entry["source"]
            if any(source.startswith(x) for x in UNSUPPORTED_SOURCES) and not a.include_unsupported:
                continue
            items = _row_search_items(
                store, entry["row"], entry["category"], entry["row_index"], source,
                context_top_k=a.context_top_k,
                context_evidence_chars=a.context_evidence_chars,
            )
            if a.max_questions_per_source:
                # cap across all rows of the same source
                used = sum(1 for r in out_rows if r["source"] == source)
                remaining = max(0, a.max_questions_per_source - used)
                items = items[:remaining]
            out_rows.extend(items)
            if len(out_rows) >= (a.limit or 10**18):
                out_rows = out_rows[: a.limit]
                break
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    avg = round(statistics.mean(len(json.dumps(r["evidence"], ensure_ascii=False))
                                for r in out_rows), 1) if out_rows else 0
    print(json.dumps({"prepared": len(out_rows), "out": str(out), "avg_evidence_chars": avg,
                      "by_source": dict(collections.Counter(r["source"] for r in out_rows))},
                     indent=2))


# ---------------------------------------------------------------------------
# strong reader (public data only)


def _mab_reader_prompt(batch):
    payload = [
        {"id": it["id"], "kind": it["kind"], "question": it["question"],
         "hint": it.get("hint"), "evidence": it["evidence"]}
        for it in batch
    ]
    return (
        "You are a careful long-term memory reader. For each item, answer the "
        "question using ONLY the provided evidence. Follow the item's hint. "
        "Give a concise answer preserving exact names, numbers, labels and "
        "wording; for numeric labels return only the number. If the evidence is "
        "insufficient return exactly \"INSUFFICIENT\". Return a JSON array only "
        "(no markdown), one object per item, with keys: id (string), answer "
        "(string).\n\nItems:\n" + json.dumps(payload, ensure_ascii=False)
    )


def cmd_answer(a):
    rows = _read_jsonl(a.input)
    if a.offset:
        rows = rows[a.offset:]
    if a.limit:
        rows = rows[: a.limit]
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in _read_jsonl(out)} if out.exists() and a.resume else set()
    remaining = [r for r in rows if r["id"] not in done]
    # Group batches by source so each prompt has a coherent task layout.
    by_source = collections.defaultdict(list)
    for r in remaining:
        by_source[r["source"]].append(r)
    fh = out.open("a", encoding="utf-8")
    total = sum((len(v) + a.batch_size - 1) // a.batch_size for v in by_source.values())
    bi = 0
    for source, source_rows in by_source.items():
        for start in range(0, len(source_rows), a.batch_size):
            bi += 1
            batch = source_rows[start : start + a.batch_size]
            prompt = _mab_reader_prompt(batch)
            try:
                raw = _run_codex(prompt, timeout=a.timeout)
                parsed = _parse_json_array(raw)
            except Exception as exc:
                print(f"[answer] batch {bi}/{total} error: {exc}", flush=True)
                continue
            by_id = {str(x.get("id")): x for x in parsed if isinstance(x, dict)}
            for item in batch:
                p = by_id.get(item["id"])
                raw_ans = p.get("answer") if p else ""
                if isinstance(raw_ans, list):
                    ans = ", ".join(str(x) for x in raw_ans)
                elif isinstance(raw_ans, dict):
                    ans = json.dumps(raw_ans, ensure_ascii=False)
                else:
                    ans = str(raw_ans or "").strip()
                fh.write(json.dumps({
                    "id": item["id"], "answer": ans,
                    "missing_from_batch_reply": p is None,
                    "refused": ans.upper().startswith("INSUFFICIENT"),
                }, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[answer] batch {bi}/{total} done ({source}, {len(batch)} items, "
                  f"{len(prompt)} prompt chars)", flush=True)
    fh.close()


# ---------------------------------------------------------------------------
# deterministic scoring (MemoryAgentBench / DensePhrases normalization)


def normalize_answer(text):
    text = str(text or "").lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def f1_score(pred, gold):
    p, g = normalize_answer(pred), normalize_answer(gold)
    special = {"yes", "no", "noanswer"}
    if (p in special or g in special) and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    if not pt or not gt:
        return 0.0
    common = sum((collections.Counter(pt) & collections.Counter(gt)).values())
    if not common:
        return 0.0
    prec, rec = common / len(pt), common / len(gt)
    return 2 * prec * rec / (prec + rec)


def score_answer(prediction, references, *, source=""):
    gts = _flatten_answers(references)
    if not gts:
        return {"exact_match": False, "substring_exact_match": False, "f1": 0.0}
    p_norm = normalize_answer(prediction)
    norm_gts = [normalize_answer(x) for x in gts]
    exact = any(p_norm == g for g in norm_gts)
    substring = any(bool(g) and g in p_norm for g in norm_gts)
    f1 = max((f1_score(prediction, gt) for gt in gts), default=0.0)
    out = {"exact_match": bool(exact), "substring_exact_match": bool(substring),
           "f1": round(float(f1), 4)}
    if source.startswith("eventqa"):
        pred_low = str(prediction or "").lower()
        ans_low = [str(x).lower() for x in references] if isinstance(references, list) else [str(references).lower()]
        out["eventqa_recall"] = int(bool(ans_low) and all(x in pred_low for x in ans_low))
    return out


def clean_movie_name(text):
    text = str(text or "").split("/")[-1]
    text = text.replace("_", " ").replace("-", " ").replace(">", " ")
    text = re.sub(r"\([^()]*\)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_recsys_predictions(text, name_to_id):
    text = str(text or "").strip()
    if text.startswith("["):
        try:
            vals = json.loads(text)
            if isinstance(vals, list):
                text = "\n".join(str(v) for v in vals)
        except Exception:
            pass
    parts = []
    for line in text.splitlines():
        line = re.sub(r"^\s*\d+[\.\)]\s*", "", line).strip()
        if not line:
            continue
        # Prefer commas inside a single line; otherwise treat one title per line.
        if "," in line:
            parts.extend(p.strip() for p in line.split(",") if p.strip())
        else:
            parts.append(line)
    out = []
    for part in parts:
        part = re.sub(r"^\s*\d+[\.\)]\s*", "", part).strip()
        key = clean_movie_name(part).lower()
        if key in name_to_id:
            out.append(name_to_id[key])
    return out


def _recsys_recalls(pred_ids, gold_ids):
    gold = [str(x) for x in (gold_ids or [])]
    if not gold:
        return None
    def recall_at(k):
        hits = sum(1 for g in gold if g in pred_ids[:k])
        return hits / len(gold)
    return {"recsys_recall@1": recall_at(1), "recsys_recall@5": recall_at(5),
            "recsys_recall@10": recall_at(10)}


def cmd_report(a):
    prepared = {r["id"]: r for r in _read_jsonl(a.prepared)}
    answers = {r["id"]: r for r in _read_jsonl(a.answers)}
    entity_map = None
    if a.entity_map:
        raw = json.loads(Path(a.entity_map).expanduser().read_text(encoding="utf-8"))
        entity_map = {}
        for name, mid in raw.items():
            entity_map[clean_movie_name(name).lower()] = str(mid)
    rows = []
    for tid, p in prepared.items():
        ans = answers.get(tid)
        if ans is None:
            continue
        pred = str(ans.get("answer") or "")
        metrics = score_answer(pred, p.get("reference") or [], source=p.get("source", ""))
        if entity_map is not None and str(p.get("source", "")).startswith("recsys_redial"):
            pred_ids = _parse_recsys_predictions(pred, entity_map)
            gold_ids = _flatten_answers(p.get("reference") or [])
            rec = _recsys_recalls(pred_ids, gold_ids)
            if rec:
                metrics.update(rec)
        rows.append({
            "id": tid, "source": p.get("source"), "category": p.get("category"),
            "refused": bool(ans.get("refused")) or pred.upper().startswith("INSUFFICIENT"),
            "prediction": pred, "references": p.get("reference"),
            **metrics,
        })

    def summ(rs):
        n = len(rs)
        if not n:
            return {"n": 0}
        out = {
            "n": n,
            "refused_rate": round(sum(bool(r["refused"]) for r in rs) / n, 4),
            "exact_match": round(sum(bool(r["exact_match"]) for r in rs) / n, 4),
            "substring_exact_match": round(sum(bool(r["substring_exact_match"]) for r in rs) / n, 4),
            "mean_f1": round(sum(float(r["f1"]) for r in rs) / n, 4),
        }
        if any("eventqa_recall" in r for r in rs):
            ev = [r for r in rs if "eventqa_recall" in r]
            out["eventqa_recall"] = round(sum(bool(r["eventqa_recall"]) for r in ev) / len(ev), 4)
        for metric in ("recsys_recall@1", "recsys_recall@5", "recsys_recall@10"):
            if any(metric in r for r in rs):
                rv = [r for r in rs if metric in r]
                out[metric] = round(sum(float(r[metric]) for r in rv) / len(rv), 4)
        return out

    by_source = collections.defaultdict(list)
    by_category = collections.defaultdict(list)
    for r in rows:
        by_source[str(r["source"])].append(r)
        by_category[str(r["category"])].append(r)
    summary = {
        "n_prepared": len(prepared),
        "n_answered": len(rows),
        "overall": summ(rows),
        "by_source": {k: summ(v) for k, v in sorted(by_source.items())},
        "by_category": {k: summ(v) for k, v in sorted(by_category.items())},
    }
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows},
                                          ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    ig = sub.add_parser("ingest")
    ig.add_argument("--data-dir", required=True)
    ig.add_argument("--db", required=True)
    ig.add_argument("--sources", default=None,
                    help="comma-separated source prefixes (default: all rows)")
    ig.add_argument("--embedder", default="hash", choices=["hash", "none"])
    ig.set_defaults(func=cmd_ingest)

    pr = sub.add_parser("prepare")
    pr.add_argument("--db", required=True)
    pr.add_argument("--data-dir", required=True)
    pr.add_argument("--sources", default=None)
    pr.add_argument("--out", required=True)
    pr.add_argument("--limit", type=int)
    pr.add_argument("--max-questions-per-source", type=int)
    pr.add_argument("--context-top-k", type=int, default=15,
                    help="top chunks for generic context-document tasks")
    pr.add_argument("--context-evidence-chars", type=int, default=14000,
                    help="evidence character budget for generic context-document tasks")
    pr.add_argument("--include-unsupported", action="store_true")
    pr.set_defaults(func=cmd_prepare)

    an = sub.add_parser("answer")
    an.add_argument("--in", dest="input", required=True)
    an.add_argument("--out", required=True)
    an.add_argument("--batch-size", type=int, default=10)
    an.add_argument("--offset", type=int, default=0)
    an.add_argument("--limit", type=int)
    an.add_argument("--timeout", type=int, default=300)
    an.add_argument("--resume", action="store_true")
    an.set_defaults(func=cmd_answer)

    rp = sub.add_parser("report")
    rp.add_argument("--prepared", required=True)
    rp.add_argument("--answers", required=True)
    rp.add_argument("--entity-map", default=None,
                    help="entity2id.json for recsys_redial recall@k scoring")
    rp.add_argument("--out", default=None)
    rp.set_defaults(func=cmd_report)

    a = p.parse_args(argv)
    if getattr(a, "sources", None):
        a.sources = [s.strip() for s in a.sources.split(",") if s.strip()]
    a.func(a)
    return 0


def cmd_ingest(a):
    rows = load_mabench_rows(a.data_dir, sources=a.sources)
    with MemoryStore(a.db) as store:
        summary = ingest_mabench(store, rows, embedder=None if a.embedder == "none" else a.embedder)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
