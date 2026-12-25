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

import os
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


_EMBEDDER_CACHE = {}
_DENSE_CACHE = {}


def _get_embedder(kind, model_path):
    key = (kind, model_path)
    emb = _EMBEDDER_CACHE.get(key)
    if emb is None:
        emb = make_embedder(kind, model_path=model_path)
        _EMBEDDER_CACHE[key] = emb
    return emb


def _load_dense_matrix(store, model, dim):
    """Cache all vectors for a model; invalidate when the table changes."""
    sig = store.conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(message_id),0), COALESCE(SUM(message_id),0) "
        "FROM embeddings WHERE model = ?",
        (model,),
    ).fetchone()
    signature = (int(sig[0]), int(sig[1]), int(sig[2]))
    key = (str(getattr(store, "path", "")), model, dim)
    cached = _DENSE_CACHE.get(key)
    if cached is not None and cached["signature"] == signature:
        return cached
    rows = store.conn.execute(
        "SELECT message_id, vec FROM embeddings WHERE model = ?", (model,)
    ).fetchall()
    if not rows:
        entry = {"signature": signature, "ids": np.zeros(0, dtype=np.int64),
                 "mat": np.zeros((0, dim), dtype=np.float32)}
        _DENSE_CACHE[key] = entry
        return entry
    ids = np.fromiter((int(r["message_id"]) for r in rows), dtype=np.int64, count=len(rows))
    mat = np.stack([np.frombuffer(r["vec"], dtype="<f2").astype(np.float32) for r in rows])
    if mat.shape[1] != dim:
        mat = np.zeros((0, dim), dtype=np.float32)
    entry = {"signature": signature, "ids": ids, "mat": mat}
    _DENSE_CACHE[key] = entry
    return entry


def _dense_candidates(store, query, filters, limit=120):
    model = store.get_meta("embed_model")
    if not model:
        return []
    kind = store.get_meta("embed_kind", "hash")
    try:
        embedder = _get_embedder(kind, store.get_meta("embed_model_path") or None)
    except Exception:
        return []
    qv = embedder.embed_one(query)
    dim = int(store.get_meta("embed_dim") or len(qv))
    if len(qv) != dim:
        return []
    entry = _load_dense_matrix(store, model, dim)
    if entry["mat"].shape[0] == 0:
        return []
    ids, mat = entry["ids"], entry["mat"]
    where, params = filters.clauses("m")
    if where:
        allowed = np.fromiter(
            (int(r["id"]) for r in store.conn.execute(
                f"SELECT m.id FROM messages m WHERE 1=1{where}", params
            )),
            dtype=np.int64,
        )
        if allowed.size == 0:
            return []
        mask = np.isin(ids, allowed)
        ids = ids[mask]
        mat = mat[mask]
        if ids.size == 0:
            return []
    scores = mat @ qv.astype(np.float32)
    # Optional Rocchio pseudo-relevance feedback: blend the query with the
    # average of its top dense neighbours before ranking.  Off by default;
    # experiments can enable it through MEMORY_ROCHIO_ALPHA.
    alpha = float(os.environ.get("MEMORY_ROCHIO_ALPHA", "0") or 0)
    if alpha > 0 and len(ids) > 1:
        seed_n = min(5, len(ids))
        top_seed = np.argpartition(-scores, seed_n - 1)[:seed_n]
        centroid = mat[top_seed].mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 0:
            q2 = qv.astype(np.float32) + alpha * (centroid / norm)
            q2n = float(np.linalg.norm(q2))
            if q2n > 0:
                scores = mat @ (q2 / q2n)
    k = min(limit, len(ids))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [(int(ids[i]), float(scores[i])) for i in top]


def search(store, query, top_k=8, *, project=None, session_id=None, as_of=None,
           since=None, until=None, role=None, kinds=None, max_text_chars=4000,
           neighbors=None):
    """Return the top fused candidates; optional multi-query expansion.

    Expansion is controlled by ``expand`` (default from environment variable
    ``MEMORY_QUERY_EXPANSION``).  It takes distinctive terms from the top
    initial hits, issues a second retrieval and fuses the two rankings.  This
    is a deterministic pseudo-relevance-feedback pass for multi-turn/multi-hop
    questions.
    """
    query = (query or "").strip()
    if not query:
        return []
    filters = Filters(project, session_id, as_of, since, until, role, kinds)
    base = _search_base(store, query, top_k, filters, max_text_chars, neighbors)
    if not _expansion_enabled() or len(base) < 2:
        return base
    extra_terms = _expansion_terms(base, query, max_terms=6)
    if not extra_terms:
        return base
    expanded = query + " " + " ".join(extra_terms)
    extra = _search_base(store, expanded, top_k, filters, max_text_chars, neighbors)
    return _fuse_rankings(base, extra, top_k)


def _expansion_enabled(expand=None):
    if expand is None:
        raw = os.environ.get("MEMORY_QUERY_EXPANSION", "0").strip().lower()
        return raw in ("1", "true", "yes", "on")
    return bool(expand)


def _expansion_terms(results, query, max_terms=6):
    from collections import Counter

    stop = STOP
    qterms = set(query_terms(query))
    df = Counter()
    tf = Counter()
    for r in results[:5]:
        toks = [
            w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'-]{2,}", r.get("text") or "")
            if w.lower() not in stop and w.lower() not in qterms
        ]
        for w in set(toks):
            df[w] += 1
        for w in toks:
            tf[w] += 1
    # prefer terms shared by several top hits, then frequent ones
    ranked = sorted(df, key=lambda w: (-df[w], -tf[w], w))
    return ranked[:max_terms]


def _fuse_rankings(base, extra, top_k):
    scores = {}
    items = {}
    for res, weight in ((base, 1.0), (extra, 0.8)):
        for rank, item in enumerate(res, 1):
            mid = item["message_id"]
            scores[mid] = scores.get(mid, 0.0) + weight / (60.0 + rank)
            items.setdefault(mid, item)
    ordered = sorted(scores, key=lambda m: -scores[m])[:top_k]
    out = []
    for mid in ordered:
        item = dict(items[mid])
        item["score"] = round(scores[mid], 6)
        out.append(item)
    return out


def _search_base(store, query, top_k, filters, max_text_chars, neighbors):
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


def _legacy_search(store, query, top_k=8, *, project=None, session_id=None, as_of=None,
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

    def add(item, budget):
        nonlocal used
        mid = item["message_id"]
        if mid in seen:
            return False
        text = item.get("text")
        if text is None:
            text = store.reopen(mid)["text"]
        room = budget - used
        if room <= 120:
            return False
        item = dict(item)
        if len(text) > room:
            text = text[: max(0, room - 24)] + "\n[...truncated, reopen for full text]"
            item["truncated"] = True
        item["text"] = text
        seen.add(mid)
        pack.append(item)
        used += len(text)
        return True

    # Grouped evidence windows: each hit is followed by its adjacent turns so a
    # matched user question carries the assistant answer with it.  Remaining
    # space then serves the next hit's window.
    for hit in results:
        if used >= max_chars:
            break
        if not add(hit, max_chars):
            continue
        if neighbors:
            adjacent = store.neighbors(hit["message_id"], radius=neighbors)
            if hit.get("role") == "user":
                adjacent.sort(key=lambda n: (0 if n["seq"] > hit["seq"] else 1, abs(n["seq"] - hit["seq"])))
            else:
                adjacent.sort(key=lambda n: (0 if n["seq"] < hit["seq"] else 1, abs(n["seq"] - hit["seq"])))
            for nb in adjacent:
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
                if not add(nb_item, max_chars):
                    break
    return pack
