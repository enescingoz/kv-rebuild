"""SQLite storage for the lossless, verifiable long-term memory layer.

The store keeps:
  * content-addressed compressed raw text blobs (byte-exact reopening)
  * a single lossless token tape (Qwen token IDs) with per-message spans
  * session/message provenance (project, timestamp, role, source location)
  * contentless FTS5 and trigram indexes for lexical and substring retrieval
  * optional dense vectors for hybrid retrieval

Everything except the FTS/embedding indexes is a primary source of truth and
can be verified and reopened independently.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import zlib
from pathlib import Path

SCHEMA_VERSION = "1"

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS blobs (
    sha TEXT PRIMARY KEY,
    codec TEXT NOT NULL,
    data BLOB NOT NULL,
    raw_bytes INTEGER NOT NULL,
    raw_chars INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    provider TEXT,
    project_path TEXT,
    started_at TEXT,
    ended_at TEXT,
    source TEXT,
    meta TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'message',
    ts TEXT,
    project_path TEXT,
    text_sha TEXT NOT NULL,
    text_len INTEGER NOT NULL,
    tape_offset INTEGER,
    tape_len INTEGER,
    source TEXT,
    source_ref TEXT,
    meta TEXT,
    UNIQUE(session_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_messages_session_seq ON messages(session_id, seq);
CREATE INDEX IF NOT EXISTS idx_messages_ts ON messages(ts);
CREATE INDEX IF NOT EXISTS idx_messages_project ON messages(project_path);
CREATE INDEX IF NOT EXISTS idx_messages_session_tape ON messages(session_id, tape_offset);
CREATE TABLE IF NOT EXISTS embeddings (
    message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL,
    PRIMARY KEY (message_id, model)
);
CREATE TABLE IF NOT EXISTS token_tape (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    sha TEXT NOT NULL,
    data BLOB NOT NULL,
    n_tokens INTEGER NOT NULL,
    tokenizer TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
    text, content='', contentless_delete=1, tokenize='porter unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS fts_tri USING fts5(
    text, content='', contentless_delete=1, tokenize='trigram'
);
"""


def normalize_ts(value):
    """Keep ISO-8601 UTC strings lexicographically sortable."""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if s.endswith("Z"):
        return s
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return s + "T00:00:00Z"
    return s


class MemoryStore:
    def __init__(self, path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA synchronous = NORMAL")
        self.conn.executescript(SCHEMA)
        self._set_meta_default("schema_version", SCHEMA_VERSION)
        self.conn.commit()

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _set_meta_default(self, key, value):
        self.conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)", (key, value)
        )

    def set_meta(self, key, value):
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )

    def get_meta(self, key, default=None):
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    # ---- lossless blob storage -------------------------------------------------
    def put_text(self, text):
        raw = text.encode("utf-8")
        sha = hashlib.sha256(raw).hexdigest()
        row = self.conn.execute("SELECT 1 FROM blobs WHERE sha = ?", (sha,)).fetchone()
        if not row:
            data = zlib.compress(raw, 9)
            self.conn.execute(
                "INSERT INTO blobs(sha, codec, data, raw_bytes, raw_chars) VALUES (?, ?, ?, ?, ?)",
                (sha, "zlib", data, len(raw), len(text)),
            )
        return sha

    def get_text(self, sha, verify=True):
        row = self.conn.execute(
            "SELECT codec, data FROM blobs WHERE sha = ?", (sha,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Missing blob {sha}")
        if row["codec"] == "zlib":
            raw = zlib.decompress(row["data"])
        else:
            raise ValueError(f"Unknown blob codec {row['codec']}")
        if verify and hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Blob checksum mismatch for {sha}")
        return raw.decode("utf-8")

    # ---- sessions and messages ------------------------------------------------
    def clear_session(self, session_id):
        rows = self.conn.execute(
            "SELECT id FROM messages WHERE session_id = ?", (session_id,)
        ).fetchall()
        ids = [r["id"] for r in rows]
        if ids:
            q = ",".join("?" for _ in ids)
            self.conn.execute(f"DELETE FROM embeddings WHERE message_id IN ({q})", ids)
            self.conn.execute(f"DELETE FROM fts WHERE rowid IN ({q})", ids)
            self.conn.execute(f"DELETE FROM fts_tri WHERE rowid IN ({q})", ids)
            self.conn.execute(f"DELETE FROM messages WHERE id IN ({q})", ids)
        self.conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def put_session(self, session):
        self.conn.execute(
            "INSERT INTO sessions(id, provider, project_path, started_at, ended_at, source, meta) "
            "VALUES (:id, :provider, :project_path, :started_at, :ended_at, :source, :meta) "
            "ON CONFLICT(id) DO UPDATE SET provider=excluded.provider, "
            "project_path=excluded.project_path, started_at=excluded.started_at, "
            "ended_at=excluded.ended_at, source=excluded.source, meta=excluded.meta",
            {
                "id": session["id"],
                "provider": session.get("provider"),
                "project_path": session.get("project_path"),
                "started_at": normalize_ts(session.get("started_at")),
                "ended_at": normalize_ts(session.get("ended_at")),
                "source": session.get("source"),
                "meta": json.dumps(session.get("meta") or {}, ensure_ascii=False),
            },
        )

    def insert_message(self, session_id, seq, role, text, *, kind="message", ts=None,
                       project_path=None, source=None, source_ref=None, meta=None):
        sha = self.put_text(text)
        cur = self.conn.execute(
            "INSERT INTO messages(session_id, seq, role, kind, ts, project_path, "
            "text_sha, text_len, source, source_ref, meta) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_id, seq, role, kind, normalize_ts(ts), project_path,
                sha, len(text), source, source_ref,
                json.dumps(meta or {}, ensure_ascii=False),
            ),
        )
        mid = cur.lastrowid
        self.conn.execute("INSERT INTO fts(rowid, text) VALUES (?, ?)", (mid, text))
        self.conn.execute("INSERT INTO fts_tri(rowid, text) VALUES (?, ?)", (mid, text))
        return mid

    def message(self, message_id):
        row = self.conn.execute(
            "SELECT * FROM messages WHERE id = ?", (message_id,)
        ).fetchone()
        return dict(row) if row else None

    def reopen(self, message_id):
        """Return the message with byte-exact text verified against its hash."""
        m = self.message(message_id)
        if m is None:
            raise KeyError(f"Unknown message {message_id}")
        text = self.get_text(m["text_sha"], verify=True)
        m["text"] = text
        return m

    def neighbors(self, message_id, radius=1):
        m = self.message(message_id)
        if m is None:
            return []
        rows = self.conn.execute(
            "SELECT id FROM messages WHERE session_id = ? AND seq BETWEEN ? AND ? "
            "AND id != ? ORDER BY seq",
            (m["session_id"], m["seq"] - radius, m["seq"] + radius, message_id),
        ).fetchall()
        out = []
        for r in rows:
            item = self.reopen(r["id"])
            item["is_neighbor"] = True
            out.append(item)
        return out

    # ---- token tape ------------------------------------------------------------
    def store_token_tape(self, tape_bytes, n_tokens, tokenizer):
        sha = hashlib.sha256(tape_bytes).hexdigest()
        self.conn.execute(
            "INSERT INTO token_tape(id, sha, data, n_tokens, tokenizer) VALUES (1, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET sha=excluded.sha, data=excluded.data, "
            "n_tokens=excluded.n_tokens, tokenizer=excluded.tokenizer",
            (sha, tape_bytes, n_tokens, tokenizer),
        )
        return sha

    def get_token_tape(self):
        row = self.conn.execute("SELECT * FROM token_tape WHERE id = 1").fetchone()
        return dict(row) if row else None

    def update_message_tape(self, rows):
        # rows: iterable of (tape_offset, tape_len, message_id)
        self.conn.executemany(
            "UPDATE messages SET tape_offset = ?, tape_len = ? WHERE id = ?", rows
        )

    # ---- embeddings ------------------------------------------------------------
    def put_embeddings(self, model, dim, rows):
        # rows: iterable of (message_id, bytes)
        self.conn.executemany(
            "INSERT INTO embeddings(message_id, model, dim, vec) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(message_id, model) DO UPDATE SET dim=excluded.dim, vec=excluded.vec",
            ((mid, model, dim, blob) for mid, blob in rows),
        )

    def embedding_meta(self):
        return self.get_meta("embed_model"), self.get_meta("embed_dim")

    # ---- reporting and verification -------------------------------------------
    def stats(self):
        c = self.conn
        row = c.execute(
            "SELECT COUNT(*) AS messages, COUNT(DISTINCT session_id) AS sessions, "
            "SUM(text_len) AS chars FROM messages"
        ).fetchone()
        blob = c.execute(
            "SELECT COUNT(*) AS blobs, COALESCE(SUM(length(data)),0) AS bytes "
            "FROM blobs"
        ).fetchone()
        by_role = {
            r["role"]: r["n"]
            for r in c.execute("SELECT role, COUNT(*) AS n FROM messages GROUP BY role")
        }
        tape = self.get_token_tape()
        emb = c.execute(
            "SELECT model, COUNT(*) AS n, MIN(dim) AS dim FROM embeddings GROUP BY model"
        ).fetchall()
        tape_bytes = len(tape["data"]) if tape else 0
        tape_tokens = tape["n_tokens"] if tape else 0
        covered = c.execute(
            "SELECT COUNT(*) AS n FROM messages WHERE tape_offset IS NOT NULL"
        ).fetchone()["n"]
        return {
            "db_bytes": self.path.stat().st_size if self.path.exists() else 0,
            "sessions": row["sessions"] or 0,
            "messages": row["messages"] or 0,
            "text_chars": row["chars"] or 0,
            "roles": by_role,
            "blobs": blob["blobs"],
            "blob_compressed_bytes": blob["bytes"],
            "tape_tokens": tape_tokens,
            "tape_bytes": tape_bytes,
            "tape_messages_covered": covered,
            "embeddings": [dict(r) for r in emb],
            "embedder": self.get_meta("embed_model"),
        }

    def verify(self, decode_tape=False):
        """Verify blob hashes, optional token tape decode and message references."""
        c = self.conn
        bad = []
        n_blobs = 0
        for r in c.execute("SELECT sha, codec, data FROM blobs"):
            n_blobs += 1
            try:
                raw = zlib.decompress(r["data"]) if r["codec"] == "zlib" else None
                if raw is None or hashlib.sha256(raw).hexdigest() != r["sha"]:
                    bad.append(("blob", r["sha"]))
            except Exception:
                bad.append(("blob", r["sha"]))
        missing = c.execute(
            "SELECT COUNT(*) AS n FROM messages m LEFT JOIN blobs b ON b.sha = m.text_sha "
            "WHERE b.sha IS NULL"
        ).fetchone()["n"]
        tape = self.get_token_tape()
        tape_ok = None
        if tape is not None:
            if hashlib.sha256(tape["data"]).hexdigest() != tape["sha"]:
                bad.append(("tape", tape["sha"]))
                tape_ok = False
            else:
                tape_ok = True
                if decode_tape:
                    from .tape import Tape

                    try:
                        n = Tape(tape["data"]).verify()
                        tape_ok = n == tape["n_tokens"]
                        if not tape_ok:
                            bad.append(("tape_length", str(n)))
                    except Exception as exc:
                        tape_ok = False
                        bad.append(("tape_decode", str(exc)))
        spans_ok = True
        if tape_ok:
            over = c.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE tape_offset IS NOT NULL AND "
                "(tape_offset < 0 OR tape_len < 1 OR tape_offset + tape_len > ?)",
                (tape["n_tokens"],),
            ).fetchone()["n"]
            spans_ok = over == 0
            if not spans_ok:
                bad.append(("tape_spans", str(over)))
        return {
            "ok": not bad and missing == 0,
            "blobs_checked": n_blobs,
            "messages_missing_blobs": missing,
            "tape_ok": tape_ok,
            "tape_spans_ok": spans_ok,
            "errors": [list(x) for x in bad],
        }
