"""Hybrid retrieval over the lossless memory store.

Three complementary candidate generators run over SQLite:
  * BM25 (FTS5 porter/unicode61)
  * trigram substring search (FTS5 trigram, handles codes like 123456)
  * dense cosine similarity over locally stored embeddings

Candidates are fused with Reciprocal Rank Fusion plus a query-coverage bonus.
Project, session, role, timestamp and as-of filters are applied inside SQL so
old memories are not excluded by recency and time travel is possible.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from .embed import STOP, content_tokens, make_embedder
from .store import normalize_ts

WORD = re.compile(r"[A-Za-z0-9_]+")


def _as_of(ts):
    if ts is None:
        return None
    s = str(ts).strip()
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return s + "T23:59:59Z"
    return normalize_ts(s)


def _since(ts):
    if ts is None:
        return None
    s = str(ts).strip()
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return s + "T00:00:00Z"
    return normalize_ts(s)


def query_terms(query):
    terms = []
    for m in WORD.finditer(query):
        t = m.group(0).lower()
        if t in STOP:
            continue
        if len(t) == 1 and not t.isdigit():
            continue
        if t not in terms:
            terms.append(t)
    return terms


def _q(term):
    return '"' + term.replace('"', '""') + '"'


@dataclass
class Filters:
    project: str | None = None
    session_id: str | None = None
    as_of: str | None = None
    since: str | None = None
    until: str | None = None
    role: str | list | tuple | None = None
    kinds: str | list | tuple | None = None

    def clauses(self, alias="m"):
        sql, params = [], []
        if self.project:
            sql.append(f"{alias}.project_path LIKE ?")
            params.append(f"%{self.project}%")
        if self.session_id:
            sql.append(f"{alias}.session_id = ?")
            params.append(self.session_id)
        if self.as_of:
            sql.append(f"{alias}.ts IS NOT NULL AND {alias}.ts <= ?")
            params.append(_as_of(self.as_of))
        if self.since:
            sql.append(f"{alias}.ts IS NOT NULL AND {alias}.ts >= ?")
            params.append(_since(self.since))
        if self.until:
            sql.append(f"{alias}.ts IS NOT NULL AND {alias}.ts <= ?")
            params.append(_as_of(self.until))
        if self.role:
            roles = [self.role] if isinstance(self.role, str) else list(self.role)
            sql.append(f"{alias}.role IN ({','.join('?' for _ in roles)})")
            params.extend(roles)
        if self.kinds:
            kinds = [self.kinds] if isinstance(self.kinds, str) else list(self.kinds)
            sql.append(f"{alias}.kind IN ({','.join('?' for _ in kinds)})")
            params.extend(kinds)
        return (" AND " + " AND ".join(sql)) if sql else "", params


def _message_summary(store, mid, *, max_chars=4000):
    m = store.message(mid)
    if not m:
        return None
    text = store.get_text(m["text_sha"])
    full_len = len(text)
    truncated = full_len > max_chars
    display = text if not truncated else text[:max_chars]
    return {
        "message_id": m["id"],
        "session_id": m["session_id"],
        "seq": m["seq"],
        "role": m["role"],
        "kind": m["kind"],
        "ts": m["ts"],
        "project": m["project_path"],
        "text": display,
        "text_len": full_len,
        "truncated": truncated,
        "text_sha": m["text_sha"],
    }


def _fts_candidates(store, query, filters, limit=120):
    terms = query_terms(query)
    if not terms:
        return []
    where, params = filters.clauses("m")
    match = " OR ".join(_q(t) for t in terms)
    try:
        rows = store.conn.execute(
            f"SELECT m.id, bm25(fts) AS score FROM fts JOIN messages m ON m.id = fts.rowid "
            f"WHERE fts MATCH ?{where} ORDER BY score LIMIT ?",
            [match, *params, limit],
        ).fetchall()
        return [(r["id"], float(r["score"])) for r in rows]
    except sqlite3.OperationalError:
        return []


def _trigram_candidates(store, query, filters, limit=120):
    terms = [t for t in query_terms(query) if len(t) >= 3]
    # Also include quoted multi-word phrases from the raw query.
    for phrase in re.findall(r'"([^"]{3,})"', query):
        p = phrase.lower().strip()
        if p and p not in terms:
            terms.append(p)
    if not terms:
        return []
    where, params = filters.clauses("m")
    match = " OR ".join(_q(t) for t in terms)
    try:
        rows = store.conn.execute(
            f"SELECT m.id, bm25(fts_tri) AS score FROM fts_tri JOIN messages m ON m.id = fts_tri.rowid "
            f"WHERE fts_tri MATCH ?{where} ORDER BY score LIMIT ?",
            [match, *params, limit],
        ).fetchall()
        return [(r["id"], float(r["score"])) for r in rows]
    except sqlite3.OperationalError:
        return []


def _dense_candidates(store, query, filters, limit=120):
    model = store.get_meta("embed_model")
    if not model:
        return []
    kind = store.get_meta("embed_kind", "hash")
    try:
        embedder = make_embedder(kind)
    except Exception:
        return []
    qv = embedder.embed_one(query)
    dim = int(store.get_meta("embed_dim") or len(qv))
    if len(qv) != dim:
        return []
    where, params = filters.clauses("m")
    rows = store.conn.execute(
        f"SELECT e.message_id, e.vec FROM embeddings e JOIN messages m ON m.id = e.message_id "
        f"WHERE e.model = ?{where}",
        [model, *params],
    ).fetchall()
    if not rows:
        return []
    ids = np.fromiter((r["message_id"] for r in rows), dtype=np.int64, count=len(rows))
    # Decode float16 rows; tolerate either endianness via little-endian dtype.
    mat = np.stack([np.frombuffer(r["vec"], dtype="<f2").astype(np.float32) for r in rows])
    if mat.shape[1] != dim:
        return []
    scores = mat @ qv.astype(np.float32)
    k = min(limit, len(ids))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [(int(ids[i]), float(scores[i])) for i in top]


def search(store, query, top_k=8, *, project=None, session_id=None, as_of=None,
           since=None, until=None, role=None, kinds=None, max_text_chars=4000,
           neighbors=None):
    """Return the top fused candidates with evidence fields and scores."""
    query = (query or "").strip()
    if not query:
        return []
    filters = Filters(project, session_id, as_of, since, until, role, kinds)
    bm = _fts_candidates(store, query, filters)
    tri = _trigram_candidates(store, query, filters)
    dense = _dense_candidates(store, query, filters)
    terms = query_terms(query)
    # Reciprocal rank fusion; dense and trigram are weighted slightly under BM25.
    scores = {}
    components = {}
    for name, ranked, weight in (("bm25", bm, 1.0), ("trigram", tri, 0.85), ("dense", dense, 0.85)):
        for rank, (mid, raw) in enumerate(ranked, 1):
            scores[mid] = scores.get(mid, 0.0) + weight / (60.0 + rank)
            components.setdefault(mid, {})[name] = raw
    if not scores:
        return []
    # Re-rank fused candidates with query coverage and exact substring evidence.
    ordered = sorted(scores.items(), key=lambda kv: -kv[1])
    # Only need text for the top candidates; most retrieval quality lives here.
    shortlist = [mid for mid, _ in ordered[: min(len(ordered), max(200, top_k * 8))]]
    rescored = []
    for mid in shortlist:
        m = store.message(mid)
        if not m:
            continue
        text = store.get_text(m["text_sha"])
        lower = text.lower()
        covered = sum(1 for t in terms if t in lower)
        coverage = covered / len(terms) if terms else 0.0
        all_terms = bool(terms) and covered == len(terms)
        # explicit numbers/codes count more than common prose words
        code_hit = any(t.isdigit() and t in lower for t in terms) or any(
            re.search(r"[0-9a-f]{6,}", t) and t in lower for t in terms
        )
        final = scores[mid] + 0.012 * coverage + (0.012 if all_terms else 0.0) + (0.02 if code_hit else 0.0)
        rescored.append((mid, final, coverage, all_terms, code_hit))
    rescored.sort(key=lambda x: -x[1])
    out = []
    for mid, final, coverage, all_terms, code_hit in rescored[:top_k]:
        item = _message_summary(store, mid, max_chars=max_text_chars)
        if not item:
            continue
        item["score"] = round(final, 6)
        item["coverage"] = round(coverage, 3)
        item["all_terms"] = all_terms
        item["code_hit"] = code_hit
        item["components"] = components.get(mid, {})
        out.append(item)
    if neighbors:
        # optional immediate context expansion for callers that want it
        out = evidence_pack(store, out, neighbors=neighbors, max_chars=max_text_chars)
    return out


def evidence_pack(store, results, *, neighbors=1, max_chars=12000):
    """Build a bounded evidence pack around top hits.

    Each hit is kept with its source id; one neighbour before/after inside the
    same session is added when it fits.  Returns a list in relevance order
    (neighbours directly after their hit) and marks neighbours with
    ``is_neighbor``.  No text is invented: every entry is reopened from the
    lossless blob store.
    """
    if not results:
        return []
    pack, seen, used = [], set(), 0
    for hit in results:
        candidates = [hit]
        if neighbors:
            for nb in store.neighbors(hit["message_id"], radius=neighbors):
                nb_item = {
                    "message_id": nb["id"],
                    "session_id": nb["session_id"],
                    "seq": nb["seq"],
                    "role": nb["role"],
                    "kind": nb["kind"],
                    "ts": nb["ts"],
                    "project": nb["project_path"],
                    "text": nb["text"],
                    "text_len": len(nb["text"]),
                    "truncated": False,
                    "text_sha": nb["text_sha"],
                    "score": None,
                    "is_neighbor": True,
                }
                candidates.append(nb_item)
        for item in candidates:
            mid = item["message_id"]
            if mid in seen:
                continue
            text = item.get("text")
            if text is None:
                full = store.reopen(mid)["text"]
                text = full
            room = max_chars - used
            if room <= 200:
                break
            if len(text) > room:
                text = text[: max(0, room - 24)] + "\n[...truncated, reopen for full text]"
                item = {**item, "truncated": True}
            seen.add(mid)
            item = dict(item)
            item["text"] = text
            pack.append(item)
            used += len(text)
        if used >= max_chars:
            break
    return pack
