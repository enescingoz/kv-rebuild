"""Strong-reader evaluation using a logged-in Codex CLI (public data only).

This harness is for PUBLIC benchmarks (LoCoMo / LongMemEval-S) only.  Do not
run it on private memory stores: prompts are sent to the user's Codex
subscription for answering and judging.  Prepared prompts contain evidence
from the public benchmark and never include reference answers in the reader
prompt.

Pipeline:
  prepare : build evidence packs from the memory store -> prepared JSONL
  answer  : batch questions + evidence through `codex exec`, parse JSON answers
  judge   : batch (question, reference, answer) through `codex exec` -> judgments
  report  : summarize answer/judge accuracy and citation validity

Example:
  python -m memory.benchmarks.codex_eval prepare --benchmark locomo \
      --db memory_results/locomo.sqlite3 --data memory_results/locomo10.json \
      --out memory_results/locomo_codex_prepared.jsonl
  python -m memory.benchmarks.codex_eval answer --in ... --out ... --batch-size 10
  python -m memory.benchmarks.codex_eval judge --prepared ... --answers ... --out ...
  python -m memory.benchmarks.codex_eval report --prepared ... --answers ... --judged ... --out ...
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from .locomo import dia_id_of, ingest_locomo, load_locomo, token_f1
from .longmemeval import load_lme, parse_lme_date, select_rows
from ..retrieve import evidence_pack, search
from ..store import MemoryStore


# ---------------------------------------------------------------------------
# preparation


def _locomo_prepare(store, data, *, max_questions=None, top_k=12, neighbors=4,
                    max_evidence_chars=9000):
    rows = []
    count = 0
    for smp in data:
        sid = f"locomo/{smp.get('sample_id')}"
        for qi, qa in enumerate(smp.get("qa", [])):
            if max_questions and count >= max_questions:
                return rows
            res = search(store, qa["question"], top_k=top_k, project=sid, max_text_chars=max_evidence_chars)
            pack = evidence_pack(store, res, neighbors=neighbors, max_chars=max_evidence_chars)
            ev = [
                {"id": str(p["message_id"]), "role": p.get("role"), "date": p.get("ts"),
                 "text": p["text"]}
                for p in pack
            ]
            rows.append({
                "id": f"locomo-{smp.get('sample_id')}-{qi}",
                "benchmark": "locomo", "sample_id": str(smp.get("sample_id")), "qidx": qi,
                "category": qa.get("category"), "question": qa["question"],
                "reference": qa.get("answer"),
                "answerable": qa.get("answer") is not None,
                "evidence_ids_expected": [str(x) for x in (qa.get("evidence") or [])],
                "evidence": ev,
            })
            count += 1
    return rows


def _session_grouped_evidence(store, question, project, *, top_k_search=60,
                              max_sessions=3, session_neighbors=2, max_chars=9000):
    """Group top message hits by session, then include their nearby turns."""
    res = search(store, question, top_k=top_k_search, project=project, max_text_chars=2000)
    groups = {}
    for r in res:
        groups.setdefault(r["session_id"], []).append(r)
    out, used = [], 0
    for sid, hits in list(groups.items())[:max_sessions]:
        seqs = set()
        for h in hits[:4]:
            s = h["seq"]
            seqs.update(range(s - session_neighbors, s + session_neighbors + 1))
        if not seqs:
            continue
        marks = ",".join("?" for _ in seqs)
        rows = store.conn.execute(
            f"SELECT id, seq FROM messages WHERE session_id = ? AND seq IN ({marks}) ORDER BY seq",
            [sid, *sorted(seqs)],
        ).fetchall()
        for row in rows:
            if used >= max_chars:
                break
            m = store.reopen(row["id"])
            room = max_chars - used
            if room < 80:
                break
            text = m["text"]
            if len(text) > room:
                text = text[: max(0, room - 24)] + " [...]"
            out.append({"id": str(m["id"]), "role": m["role"], "date": m["ts"],
                        "session": sid, "text": text})
            used += len(text)
        if used >= max_chars:
            break
    return out


def _session_diverse_evidence(store, question, project, *, top_k_search=60, top_k=12,
                              neighbors=2, max_sessions=14, base_chars=10000,
                              max_chars=22000, session_user_chars=1200,
                              session_user_message_chars=350):
    """Base evidence pack plus compact user-turn digests across candidate sessions.

    LongMemEval questions often need facts spread across sessions (aggregation)
    or preferences stated by the user.  The flat base pack preserves core
    high-ranking evidence; then for each top candidate session (base sessions
    first, then further search sessions) all short user turns are appended,
    capped per session.  User turns carry most personal facts/preferences and
    are much shorter than verbose assistant replies.
    """
    res = search(store, question, top_k=top_k_search, project=project, max_text_chars=8000)
    if not res:
        return []
    out, seen, used = [], set(), 0
    session_order, session_rank = [], {}

    def note_session(sid):
        if sid not in session_rank:
            session_rank[sid] = len(session_order)
            session_order.append(sid)

    bpack = evidence_pack(store, res[:top_k], neighbors=neighbors,
                          max_chars=min(base_chars, max_chars))
    for p in bpack:
        mid = p["message_id"]
        sid = p["session_id"]
        note_session(sid)
        if mid in seen:
            continue
        text = p["text"]
        room = max_chars - used
        if room <= 80:
            break
        if len(text) > room:
            text = text[: max(0, room - 24)] + " [...]"
        out.append({"id": str(mid), "role": p.get("role"), "date": p.get("ts"),
                    "text": text})
        seen.add(mid)
        used += len(text)

    groups = {}
    for r in res:
        groups.setdefault(r["session_id"], []).append(r)
    for sid in groups:
        note_session(sid)

    for sid in session_order[:max_sessions]:
        if used >= max_chars:
            break
        rows = store.conn.execute(
            "SELECT id, seq, role, ts FROM messages "
            "WHERE session_id = ? AND role = 'user' ORDER BY seq",
            (sid,),
        ).fetchall()
        session_used = 0
        for rr in rows:
            mid = rr["id"]
            if mid in seen:
                continue
            room = max_chars - used
            if room <= 80 or session_used >= session_user_chars:
                break
            m = store.reopen(mid)
            text = m["text"]
            lim = min(session_user_message_chars, room, session_user_chars - session_used)
            if len(text) > lim:
                text = text[: max(0, lim - 24)] + " [...]"
            out.append({"id": str(mid), "role": "user", "date": m["ts"],
                        "text": text})
            seen.add(mid)
            used += len(text)
            session_used += len(text)
    return out


def _lme_prepare(store, rows, data, *, max_questions=None, top_k=15, neighbors=2,
                 max_evidence_chars=9000, session_aware=False, session_diverse=False,
                 max_sessions=3, base_evidence_chars=12000,
                 session_user_chars=1200, session_user_message_chars=350, every=1):
    out = []
    selected = select_rows(rows, per_type=None, max_questions=max_questions)
    if every and every > 1:
        selected = selected[:: int(every)]
    for r in selected:
        qid = str(r["question_id"])
        project = f"longmemeval/{qid}"
        if session_diverse:
            ev = _session_diverse_evidence(
                store, r["question"], project, top_k=top_k, neighbors=neighbors,
                max_sessions=max_sessions, base_chars=base_evidence_chars,
                max_chars=max_evidence_chars,
                session_user_chars=session_user_chars,
                session_user_message_chars=session_user_message_chars,
            )
        elif session_aware:
            ev = _session_grouped_evidence(
                store, r["question"], project, max_sessions=max_sessions,
                max_chars=max_evidence_chars,
            )
        else:
            res = search(store, r["question"], top_k=top_k, project=project, max_text_chars=8000)
            pack = evidence_pack(store, res, neighbors=neighbors, max_chars=max_evidence_chars)
            ev = [
                {"id": str(p["message_id"]), "role": p.get("role"), "date": p.get("ts"),
                 "text": p["text"]}
                for p in pack
            ]
        out.append({
            "id": f"lme-{qid}", "benchmark": "longmemeval",
            "question_id": qid, "question_type": r.get("question_type"),
            "question": r["question"],
            "question_date": parse_lme_date(r.get("question_date")),
            "reference": r.get("answer"),
            "answerable": True,
            "evidence_ids_expected": [str(x) for x in (r.get("answer_session_ids") or [])],
            "evidence": ev,
        })
    return out


def cmd_prepare(a):
    with MemoryStore(a.db) as store:
        if a.benchmark == "locomo":
            data = load_locomo(a.data)
            rows = _locomo_prepare(
                store, data, max_questions=a.max_questions, top_k=a.top_k,
                neighbors=a.neighbors, max_evidence_chars=a.max_evidence_chars,
            )
        else:
            data = load_lme(a.data)
            rows = _lme_prepare(
                store, data, a.data, max_questions=a.max_questions, top_k=a.top_k,
                neighbors=a.neighbors, max_evidence_chars=a.max_evidence_chars,
                session_aware=a.session_aware, session_diverse=a.session_diverse,
                max_sessions=a.max_sessions, base_evidence_chars=a.base_evidence_chars,
                session_user_chars=a.session_user_chars,
                session_user_message_chars=a.session_user_message_chars, every=a.every,
            )
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    avg_chars = round(statistics.mean(len(json.dumps(r["evidence"], ensure_ascii=False)) for r in rows), 1) if rows else 0
    print(json.dumps({"prepared": len(rows), "out": str(out), "avg_evidence_json_chars": avg_chars}, indent=2))


# ---------------------------------------------------------------------------
# Codex CLI call


def _run_codex(prompt, *, timeout=300, workdir=None, model=None):
    with tempfile.TemporaryDirectory(prefix="codex-mem-") as td:
        wd = workdir or td
        out_file = os.path.join(td, "last.txt")
        cmd = [
            "codex", "exec", "--ephemeral", "--ignore-user-config",
            "--skip-git-repo-check", "--sandbox", "read-only", "-C", wd,
        ]
        if model:
            cmd.extend(["-m", str(model)])
        cmd.extend(["-o", out_file, "-"])
        proc = subprocess.run(
            cmd,
            input=prompt, text=True, capture_output=True, timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"codex exited {proc.returncode}: {proc.stderr[-800:]}")
        if not os.path.exists(out_file):
            raise RuntimeError("codex produced no output file")
        return Path(out_file).read_text(encoding="utf-8").strip()


def _parse_json_array(text):
    text = text.strip()
    # Strip optional markdown code fences.
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        val = json.loads(text)
    except Exception:
        m = re.search(r"\[.*\]", text, re.S)
        if not m:
            raise
        val = json.loads(m.group(0))
    if not isinstance(val, list):
        raise ValueError("Expected JSON array")
    return val


def _read_jsonl(path):
    """Read JSONL records without splitting on Unicode line separators."""
    rows = []
    with Path(path).expanduser().open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _batches(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _reader_prompt(batch):
    payload = []
    for item in batch:
        entry = {
            "id": item["id"], "question": item["question"], "evidence": item["evidence"],
        }
        if item.get("question_date"):
            entry["question_date"] = item["question_date"]
        payload.append(entry)
    return (
        "You are a careful long-term memory reader. For each item you get a question "
        "and a list of evidence messages from a long conversation history. Answer the "
        "question using ONLY the provided evidence messages. Preserve exact names, codes, "
        "numbers, dates and wording. If an item includes question_date, treat it as the "
        "date the question is being asked and use the evidence message dates to compute "
        "relative intervals (e.g. how many weeks ago an event happened). If the evidence "
        "does not contain enough information to answer, return exactly \"INSUFFICIENT\" "
        "and an empty citations list. Return a JSON array only (no markdown), one object "
        "per item, with keys: id (string), answer (concise string), citations (array of "
        "evidence id strings that support the answer).\n\nItems:\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def cmd_answer(a):
    rows = _read_jsonl(a.input)
    if a.offset:
        rows = rows[a.offset:]
    if a.limit:
        rows = rows[: a.limit]
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists() and a.resume:
        for rec in _read_jsonl(out):
            done.add(rec["id"])
    remaining = [r for r in rows if r["id"] not in done]
    fh = out.open("a", encoding="utf-8")
    for bi, batch in enumerate(_batches(remaining, a.batch_size), 1):
        prompt = _reader_prompt(batch)
        try:
            raw = _run_codex(prompt, timeout=a.timeout, model=a.model)
            parsed = _parse_json_array(raw)
        except Exception as exc:
            print(f"[batch {bi}] error: {exc}", file=sys.stderr, flush=True)
            continue
        by_id = {str(x.get("id")): x for x in parsed if isinstance(x, dict)}
        for item in batch:
            p = by_id.get(item["id"])
            if p is None:
                rec = {"id": item["id"], "answer": "", "citations": [], "error": "missing_from_batch_reply"}
            else:
                ev_ids = {str(e["id"]) for e in item["evidence"]}
                cits = [str(c) for c in (p.get("citations") or []) if str(c) in ev_ids]
                ans = str(p.get("answer") or "").strip()
                rec = {"id": item["id"], "answer": ans, "citations": cits,
                       "invalid_citations_removed": len(p.get("citations") or []) - len(cits)}
                if ans.upper().startswith("INSUFFICIENT"):
                    rec["refused"] = True
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        print(f"[answer] batch {bi}/{((len(remaining)+a.batch_size-1)//a.batch_size)} done ({len(batch)} items, {len(prompt)} prompt chars)", file=sys.stderr, flush=True)
    fh.close()


def _judge_prompt(batch):
    payload = [
        {"id": it["id"], "question": it["question"], "reference": it["reference"],
         "answer": it["answer"]}
        for it in batch
    ]
    return (
        "You are grading answers to questions using only the reference answer. For each "
        "item decide whether the answer is correct: it is correct if it expresses the same "
        "factual meaning as the reference answer, even with different wording or extra "
        "harmless detail; it is incorrect if it gives a wrong or unsupported answer, or "
        "refuses/omits the answer when the reference answer exists. Return a JSON array "
        "only (no markdown), one object per item, with keys id (string), correct "
        "(boolean), reason (short string).\n\nItems:\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def cmd_judge(a):
    prepared = {r["id"]: r for r in _read_jsonl(a.prepared)}
    answers = _read_jsonl(a.answers)
    items = []
    for ans in answers:
        p = prepared.get(ans["id"])
        if p is None:
            continue
        if p.get("reference") is None:
            items.append({"id": ans["id"], "question": p["question"], "reference": "",
                          "answer": ans.get("answer", ""), "skip": True})
        else:
            items.append({"id": ans["id"], "question": p["question"], "reference": str(p["reference"]),
                          "answer": ans.get("answer", ""), "skip": False})
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists() and a.resume:
        for rec in _read_jsonl(out):
            done.add(rec["id"])
    batch_items = [x for x in items if x["id"] not in done and not x["skip"]]
    if a.offset:
        batch_items = batch_items[a.offset:]
    if a.limit:
        batch_items = batch_items[: a.limit]
    fh = out.open("a", encoding="utf-8")
    for bi, batch in enumerate(_batches(batch_items, a.batch_size), 1):
        prompt = _judge_prompt(batch)
        try:
            raw = _run_codex(prompt, timeout=a.timeout, model=a.model)
            parsed = _parse_json_array(raw)
        except Exception as exc:
            print(f"[judge batch {bi}] error: {exc}", file=sys.stderr, flush=True)
            continue
        by_id = {str(x.get("id")): x for x in parsed if isinstance(x, dict)}
        for item in batch:
            p = by_id.get(item["id"])
            rec = {"id": item["id"], "correct": bool(p.get("correct")) if p else None,
                   "reason": str(p.get("reason", "")) if p else "missing", "raw_present": p is not None}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        print(f"[judge] batch {bi}/{(len(batch_items)+a.batch_size-1)//a.batch_size} done", file=sys.stderr, flush=True)
    fh.close()


def cmd_report(a):
    prepared = {r["id"]: r for r in _read_jsonl(a.prepared)}
    answers = {r["id"]: r for r in _read_jsonl(a.answers)}
    judged = {}
    jp = Path(a.judged).expanduser()
    if jp.exists():
        for r in _read_jsonl(jp):
            judged[r["id"]] = r
    rows = []
    for qid, p in prepared.items():
        ans = answers.get(qid)
        if ans is None:
            continue
        j = judged.get(qid, {})
        answer_text = str(ans.get("answer", ""))
        ref_norm = re.sub(r"\s+", " ", str(p.get("reference") or "").lower()).strip()
        ans_norm = re.sub(r"\s+", " ", answer_text.lower()).strip()
        rows.append({
            "id": qid, "category": p.get("category") or p.get("question_type"),
            "answerable": p.get("answerable", True),
            "refused": bool(ans.get("refused")) or answer_text.upper().startswith("INSUFFICIENT"),
            "has_valid_citation": bool(ans.get("citations")),
            "judged_correct": j.get("correct"),
            "reference": p.get("reference"), "answer": ans.get("answer"),
            "contains_reference": bool(ref_norm) and ref_norm in ans_norm,
            "exact": bool(ref_norm) and ans_norm == ref_norm,
            "token_f1": token_f1(answer_text, p.get("reference")),
        })
    def summ(rs):
        n = len(rs)
        if not n:
            return {"n": 0}
        judged_rs = [r for r in rs if r["judged_correct"] is not None]
        return {
            "n": n,
            "refused_rate": round(sum(bool(r["refused"]) for r in rs) / n, 4),
            "citation_rate": round(sum(bool(r["has_valid_citation"]) for r in rs) / n, 4),
            "llm_judge_correct_rate": round(sum(bool(r["judged_correct"]) for r in judged_rs) / len(judged_rs), 4) if judged_rs else None,
            "judged": len(judged_rs),
            "exact_rate": round(sum(bool(r["exact"]) for r in rs) / n, 4),
            "contains_reference_rate": round(sum(bool(r["contains_reference"]) for r in rs) / n, 4),
            "mean_token_f1": round(sum(float(r["token_f1"]) for r in rs) / n, 4),
        }
    by_cat = collections.defaultdict(list)
    for r in rows:
        by_cat[str(r["category"])].append(r)
    summary = {
        "n_prepared": len(prepared), "n_answered": len(rows),
        "overall": summ(rows),
        "by_category": {k: summ(v) for k, v in sorted(by_cat.items())},
    }
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("--benchmark", required=True, choices=["locomo", "longmemeval"])
    pr.add_argument("--db", required=True)
    pr.add_argument("--data", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--max-questions", type=int)
    pr.add_argument("--top-k", type=int, default=12)
    pr.add_argument("--neighbors", type=int, default=4)
    pr.add_argument("--max-evidence-chars", type=int, default=9000)
    pr.add_argument("--session-aware", action="store_true",
                    help="LongMemEval only: group top hits by session and include nearby turns")
    pr.add_argument("--session-diverse", action="store_true",
                    help="LongMemEval only: base evidence pack plus user-turn digests across sessions")
    pr.add_argument("--max-sessions", type=int, default=3)
    pr.add_argument("--base-evidence-chars", type=int, default=12000)
    pr.add_argument("--session-user-chars", type=int, default=1200,
                    help="per-session user-turn digest budget")
    pr.add_argument("--session-user-message-chars", type=int, default=350)
    pr.add_argument("--every", type=int, default=1, help="LongMemEval only: take every Nth question")
    pr.set_defaults(func=cmd_prepare)

    an = sub.add_parser("answer")
    an.add_argument("--in", dest="input", required=True)
    an.add_argument("--out", required=True)
    an.add_argument("--batch-size", type=int, default=10)
    an.add_argument("--limit", type=int)
    an.add_argument("--offset", type=int, default=0)
    an.add_argument("--timeout", type=int, default=300)
    an.add_argument("--model", default=None, help="optional Codex model slug")
    an.add_argument("--resume", action="store_true")
    an.set_defaults(func=cmd_answer)

    jg = sub.add_parser("judge")
    jg.add_argument("--prepared", required=True)
    jg.add_argument("--answers", required=True)
    jg.add_argument("--out", required=True)
    jg.add_argument("--batch-size", type=int, default=25)
    jg.add_argument("--offset", type=int, default=0)
    jg.add_argument("--limit", type=int)
    jg.add_argument("--timeout", type=int, default=300)
    jg.add_argument("--model", default=None, help="optional Codex judge model slug")
    jg.add_argument("--resume", action="store_true")
    jg.set_defaults(func=cmd_judge)

    rp = sub.add_parser("report")
    rp.add_argument("--prepared", required=True)
    rp.add_argument("--answers", required=True)
    rp.add_argument("--judged", required=True)
    rp.add_argument("--out", default=None)
    rp.set_defaults(func=cmd_report)

    a = p.parse_args(argv)
    a.func(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
