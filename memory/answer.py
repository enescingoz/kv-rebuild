"""Answering with strict evidence citation and a calibrated refusal gate.

Two readers are supported:
  * ``extractive`` (default): deterministic, no model required.  Returns short
    quoted evidence snippets with reopened message citations.  It refuses when
    the retrieval support is weak instead of inventing an answer.
  * ``openai``: an OpenAI-compatible chat-completions endpoint configured by
    MEMORY_READER_BASE_URL / MEMORY_READER_API_KEY / MEMORY_READER_MODEL.
    The model receives only the evidence pack and must cite [M:<id>] markers;
    unsupported/uncited replies are marked refused rather than trusted.

The gate uses query-term coverage, exact code hits and dense similarity to
decide whether evidence exists.  It is deliberately conservative and exposed
in the result so callers/evals can inspect why a refusal happened.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from .retrieve import evidence_pack, query_terms, search
from .embed import STOP

CITE = re.compile(r"\[M:(\d+)\]")
RAW_TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*")


def _specific_terms(question):
    """Names/codes in the question that should appear in supporting evidence."""
    toks = RAW_TOKEN.findall(question or "")
    out = []
    for i, tok in enumerate(toks):
        low = tok.lower()
        if low in STOP:
            continue
        if any(ch.isdigit() for ch in tok) or (len(tok) >= 2 and tok[0].isupper() and i > 0):
            if low not in out:
                out.append(low)
    return out


CODE_LIKE = re.compile(r"(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{5,}")


def _snippet_for(text, terms, max_chars=520):
    """Pick the densest evidence window (query terms plus salient codes)."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    lower = text.lower()
    term_positions = []
    for t in terms:
        for m in re.finditer(re.escape(t), lower):
            term_positions.append(m.start())
    code_positions = [m.start() for m in CODE_LIKE.finditer(text)]
    positions = sorted(set(term_positions + code_positions))
    if not positions:
        return text[: max_chars - 24].rstrip() + " [...]"
    best_start, best_score = max(0, min(positions[0] - max_chars // 3, len(text) - max_chars)), -1.0
    for p in positions:
        start = max(0, min(p - max_chars // 4, len(text) - max_chars))
        end = min(len(text), start + max_chars)
        window = lower[start:end]
        distinct = sum(1 for t in terms if t in window)
        counts = sum(window.count(t) for t in terms)
        code_count = sum(1 for c in CODE_LIKE.findall(text[start:end]))
        score = 2.0 * distinct + 0.15 * counts + 0.6 * min(code_count, 4)
        if score > best_score:
            best_start, best_score = start, score
    end = min(len(text), best_start + max_chars)
    prefix = "..." if best_start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return prefix + text[best_start:end].strip() + suffix


def _support(results, terms, question="", top_n=5):
    if not results:
        return {"confident": False, "reason": "no candidates", "coverage": 0.0,
                "dense": None, "code_hit": False, "missing_specific": []}
    best_cov = max(float(r.get("coverage", 0.0)) for r in results)
    best_dense = None
    for r in results:
        d = (r.get("components") or {}).get("dense")
        if d is not None and (best_dense is None or d > best_dense):
            best_dense = d
    code_hit = any(bool(r.get("code_hit")) for r in results)
    all_terms = any(bool(r.get("all_terms")) for r in results)
    joined = " ".join((r.get("text") or "").lower() for r in results[:top_n])
    missing_specific = [t for t in _specific_terms(question) if t not in joined]
    return {
        "coverage": round(best_cov, 3),
        "dense": round(best_dense, 4) if best_dense is not None else None,
        "code_hit": code_hit,
        "all_terms": all_terms,
        "missing_specific": missing_specific,
    }


def _gate(support, *, min_coverage=0.5, min_dense=0.32, semantic_dense=0.62):
    if support.get("missing_specific"):
        return False
    lexical_ok = bool(
        support.get("all_terms")
        or support.get("code_hit")
        or support.get("coverage", 0.0) >= min_coverage
    )
    dense = support.get("dense")
    dense_ok = dense is None or dense >= min_dense
    semantic_ok = dense is not None and dense >= semantic_dense
    return bool((lexical_ok and dense_ok) or semantic_ok)


SPAN_READER = None
SPAN_MODEL_SIG = None


def _get_span_reader():
    global SPAN_READER, SPAN_MODEL_SIG
    from .span_reader import SpanReader

    path = os.environ.get("MEMORY_SPAN_MODEL") or "~/models/compress_kv/reader"
    if SPAN_READER is None or SPAN_MODEL_SIG != path:
        SPAN_READER = SpanReader(path)
        SPAN_MODEL_SIG = path
    return SPAN_READER


def _span_answer(question, pack, min_margin=5.0, max_passages=8):
    reader = _get_span_reader()
    items = [p for p in pack if p.get("text")][:max_passages]
    texts = [p["text"][:4000] for p in items]
    spans = reader.spans(question, texts)
    for hit in spans:
        if not (hit.margin > min_margin):
            continue
        text = texts[hit.record]
        snippet = text[hit.start : hit.end].strip()
        if snippet:
            return snippet, [items[hit.record]["message_id"]], float(hit.margin)
    return None, [], (float(spans[0].margin) if spans else None)


def choose_reader(reader="auto"):
    if reader == "auto":
        if os.environ.get("MEMORY_READER_API_KEY") and os.environ.get("MEMORY_READER_MODEL"):
            return "openai"
        return "extractive"
    if reader not in ("extractive", "openai", "span"):
        raise ValueError(f"Unknown reader: {reader}")
    return reader


def _extractive(question, pack, terms, max_chars=1400):
    pieces = []
    citations = []
    for item in pack:
        text = item["text"]
        lower = text.lower()
        # Neighbours are kept even when they do not repeat query words: they
        # often contain the answer to a matched user question.
        if terms and not item.get("is_neighbor") and not any(t in lower for t in terms):
            continue
        snippet = _snippet_for(text, terms, max_chars=min(520, max(240, max_chars // 2)))
        if not snippet:
            continue
        when = item.get("ts") or "date unknown"
        proj = item.get("project") or "project unknown"
        pieces.append(f"[M:{item['message_id']} · {when} · {proj}] {snippet}")
        citations.append(item["message_id"])
        if sum(len(x) for x in pieces) >= max_chars or len(citations) >= 4:
            break
    answer = "\n".join(pieces) if pieces else ""
    return answer, citations


def _openai_call(question, pack, *, max_chars=12000, timeout=None):
    base = os.environ.get("MEMORY_READER_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    key = os.environ.get("MEMORY_READER_API_KEY")
    model = os.environ.get("MEMORY_READER_MODEL")
    if not key or not model:
        raise RuntimeError("Set MEMORY_READER_API_KEY and MEMORY_READER_MODEL for the openai reader")
    timeout = float(timeout or os.environ.get("MEMORY_READER_TIMEOUT", "60"))
    blocks = []
    used = 0
    for item in pack:
        if used >= max_chars:
            break
        tag = "neighbor" if item.get("is_neighbor") else "hit"
        head = (
            f"[M:{item['message_id']}] ({tag}; date={item.get('ts') or 'unknown'}; "
            f"project={item.get('project') or 'unknown'}; role={item.get('role')})"
        )
        text = item["text"]
        room = max_chars - used
        if len(text) > room:
            text = text[: max(0, room - 32)] + " [truncated]"
        blocks.append(head + "\n" + text)
        used += len(text)
    evidence = "\n\n".join(blocks)
    system = (
        "You are a careful long-term memory reader. Answer ONLY from the provided "
        "memory evidence. Cite the supporting message ids inline exactly as [M:<id>]. "
        "Preserve codes, numbers, names and dates exactly. If the evidence does not "
        "support an answer, reply exactly INSUFFICIENT. Never use outside knowledge "
        "and never invent a citation."
    )
    user = f"Question: {question}\n\nMemory evidence:\n{evidence}"
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
    }).encode("utf-8")
    req = urllib.request.Request(
        base + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"Reader API HTTP {exc.code}: {detail}") from exc
    text = payload["choices"][0]["message"]["content"]
    return str(text).strip()


def answer_question(store, question, *, reader="auto", top_k=8, project=None,
                    session_id=None, as_of=None, since=None, until=None, role=None,
                    kinds=None, neighbors=4, max_evidence_chars=12000,
                    min_coverage=0.5, min_dense=0.32, force_reader=False,
                    include_evidence=True, span_min_margin=5.0):
    """Return a structured answer with citations and reopened provenance."""
    question = (question or "").strip()
    if not question:
        raise ValueError("Empty question")
    chosen = choose_reader(reader)
    results = search(
        store, question, top_k=top_k, project=project, session_id=session_id,
        as_of=as_of, since=since, until=until, role=role, kinds=kinds,
        max_text_chars=max_evidence_chars,
    )
    terms = query_terms(question)
    support = _support(results, terms, question=question)
    confident = force_reader or _gate(support, min_coverage=min_coverage, min_dense=min_dense)
    pack = evidence_pack(store, results, neighbors=neighbors, max_chars=max_evidence_chars) if results else []
    base = {
        "question": question,
        "reader": chosen,
        "filters": {
            "project": project, "session_id": session_id, "as_of": as_of,
            "since": since, "until": until, "role": role, "kinds": kinds,
        },
        "support": support,
        "confidence": "supported" if confident else "insufficient",
    }
    if not confident or not results:
        return {
            **base,
            "refused": True,
            "answer": "I don't have enough evidence in memory to answer that.",
            "citations": [],
            "citation_details": [],
            "evidence": pack if include_evidence else [],
        }

    raw_answer = None
    span_margin = None
    if chosen == "extractive":
        answer, citations = _extractive(question, pack, terms)
        if not citations:
            return {**base, "refused": True,
                    "answer": "I don't have enough evidence in memory to answer that.",
                    "citations": [], "citation_details": [],
                    "evidence": pack if include_evidence else []}
    elif chosen == "span":
        answer, citations, span_margin = _span_answer(
            question, pack, min_margin=span_min_margin
        )
        if not citations:
            return {**base, "refused": True, "span_margin": span_margin,
                    "answer": "I don't have enough evidence in memory to answer that.",
                    "citations": [], "citation_details": [],
                    "evidence": pack if include_evidence else []}
    else:
        raw_answer = _openai_call(question, pack, max_chars=max_evidence_chars)
        refused_marker = raw_answer.strip().upper().startswith("INSUFFICIENT")
        ids = [int(x) for x in CITE.findall(raw_answer)]
        valid_ids = []
        for mid in ids:
            if store.message(mid) is not None and mid not in valid_ids:
                valid_ids.append(mid)
        # Only allow citations that are actually in the evidence pack (hits or
        # immediately adjacent context).  This prevents unsupported references.
        allowed = {item["message_id"] for item in pack}
        citations = [mid for mid in valid_ids if mid in allowed]
        if refused_marker or not citations:
            return {
                **base, "refused": True,
                "answer": "I don't have enough evidence in memory to answer that.",
                "raw_answer": raw_answer, "citations": [],
                "citation_details": [], "evidence": pack if include_evidence else [],
            }
        answer = raw_answer

    # Reopen every citation from the lossless blob store, verifying its hash.
    details = []
    for mid in citations:
        m = store.reopen(mid)
        details.append({
            "message_id": mid,
            "session_id": m["session_id"],
            "seq": m["seq"],
            "ts": m["ts"],
            "project": m["project_path"],
            "role": m["role"],
            "text_sha": m["text_sha"],
            "text": m["text"][:1200],
            "verified": True,
        })
    return {
        **base,
        "refused": False,
        "answer": answer,
        "citations": citations,
        "citation_details": details,
        "span_margin": span_margin,
        "evidence": pack if include_evidence else [],
    }
