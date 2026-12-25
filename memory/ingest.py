"""Lossless ingestion of chat/agent histories into the memory store.

Development-log importer (read-only): reads exported session directories made
of a manifest plus rollout JSONL events and/or turn-summary JSONL files.  It
extracts deduplicated user/assistant messages and falls back to turn summaries
for sessions without a rollout.  Tool calls/outputs are optional because they
are much larger and are not usually part of conversational memory.

Generic JSONL importer: one object per line with at least a text field:

    {"session_id": "...", "project": "...", "ts": "...", "role": "user",
     "text": "..."}

Timestamps are stored as UTC ISO strings without parsing loss; out-of-order
timestamps remain visible in the original ordering field ``seq``.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .tape import VOCAB, Tape

DEFAULT_TOKENIZER = "~/models/Qwen2.5-1.5B/tokenizer.json"


def content_text(content):
    """Extract human-readable text from content / content-part lists."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = content.get("content", content.get("text"))
        return content_text(content)
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict):
                for key in ("text", "content"):
                    val = part.get(key)
                    if isinstance(val, str):
                        out.append(val)
                        break
                else:
                    if isinstance(part.get("text"), dict):
                        out.append(content_text(part["text"]))
        return "\n".join(x for x in out if x)
    return ""


def _ts_of(obj, fallback=None):
    ts = obj.get("timestamp") if isinstance(obj, dict) else None
    if ts is None and isinstance(obj, dict):
        payload = obj.get("payload")
        if isinstance(payload, dict):
            ts = payload.get("timestamp")
    return ts or fallback


def parse_rollout(path, *, include_tools=False):
    """Yield (role, kind, text, ts, source_ref) records from one rollout."""
    seen = set()
    event_dialogue = []
    fallback_dialogue = []
    tools = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for lineno, line in enumerate(fh, 1):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            top_ts = d.get("timestamp")
            typ = d.get("type")
            payload = d.get("payload") if isinstance(d.get("payload"), dict) else {}
            ref = f"{Path(path).name}:{lineno}"
            if typ == "event_msg" and payload.get("type") == "item_completed":
                item = payload.get("item") if isinstance(payload.get("item"), dict) else {}
                itype = item.get("type")
                role = {"UserMessage": "user", "AgentMessage": "assistant"}.get(itype)
                if role:
                    text = content_text(item.get("content"))
                    if text and text.strip():
                        event_dialogue.append((role, "message", text, top_ts, ref))
                continue
            if typ != "response_item":
                continue
            pt = payload.get("type")
            if pt == "message":
                role = payload.get("role")
                if role in ("user", "assistant"):
                    text = content_text(payload.get("content"))
                    if text and text.strip():
                        fallback_dialogue.append((role, "message", text, top_ts, ref))
            elif include_tools and pt in ("custom_tool_call", "function_call"):
                text = content_text(payload.get("input") if "input" in payload else payload.get("arguments"))
                if text and text.strip():
                    tools.append(("tool", "tool_call", text, top_ts, ref))
            elif include_tools and pt in ("custom_tool_call_output", "function_call_output"):
                text = content_text(payload.get("output") if "output" in payload else payload.get("content"))
                if text and text.strip():
                    tools.append(("tool", "tool_output", text, top_ts, ref))

    # Event stream is canonical when available.  Response-item messages are
    # used only to fill any dialogue the event stream did not expose (or when
    # the rollout has no event stream at all).
    chosen = []
    if event_dialogue:
        for rec in event_dialogue:
            key = (rec[0], rec[2])
            if key in seen:
                continue
            seen.add(key)
            chosen.append(rec)
        # Response messages are usually duplicates, but a few user/assistant
        # turns only appear there.  Add unique ones at their position by
        # timestamp when possible; otherwise append in file order.
        extra = [r for r in fallback_dialogue if (r[0], r[2]) not in seen]
        if extra:
            for rec in extra:
                seen.add((rec[0], rec[2]))
            chosen.extend(extra)
            chosen.sort(key=lambda r: (r[3] is None, r[3] or "", r[4]))
    else:
        for rec in fallback_dialogue:
            key = (rec[0], rec[2])
            if key in seen:
                continue
            seen.add(key)
            chosen.append(rec)
    for rec in tools:
        key = (rec[1], rec[2])
        if key in seen:
            continue
        seen.add(key)
        chosen.append(rec)
    return chosen


def parse_turn_summaries(path):
    """Fallback for sessions that only have turn-complete notifications."""
    out = []
    seen = set()
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for lineno, line in enumerate(fh, 1):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            ref = f"{Path(path).name}:{lineno}"
            for text in d.get("input-messages") or []:
                if isinstance(text, str) and text.strip():
                    key = ("user", text)
                    if key not in seen:
                        seen.add(key)
                        out.append(("user", "message", text, None, ref))
            text = d.get("last-assistant-message")
            if isinstance(text, str) and text.strip():
                key = ("assistant", text)
                if key not in seen:
                    seen.add(key)
                    out.append(("assistant", "message", text, None, ref))
    return out


def _session_dirs(source):
    source = Path(source).expanduser()
    sessions = source / "sessions" if (source / "sessions").is_dir() else source
    if not sessions.is_dir():
        raise FileNotFoundError(f"Not a development-log session directory: {source}")
    return sorted(p for p in sessions.iterdir() if p.is_dir())


def _manifest(session_dir):
    p = session_dir / "manifest.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def ingest_devlogs(store, source, *, include_tools=False, limit=None,
                   build_tape=True, tokenizer_path=None, progress=None):
    """Ingest an exported development-log history.  Returns a summary dict."""
    dirs = _session_dirs(source)
    ordered = []
    for d in dirs:
        m = _manifest(d)
        ordered.append((m.get("createdAt") or "", d.name, d, m))
    ordered.sort(key=lambda x: (x[0], x[1]))
    if limit:
        ordered = ordered[: int(limit)]
    summary = Counter()
    for i, (started, dirname, d, m) in enumerate(ordered, 1):
        sid = str(m.get("id") or dirname)
        project = m.get("projectPath")
        provider = m.get("provider") or "devlogs"
        records = []
        rollouts = sorted(d.rglob("rollout-*.jsonl"))
        for r in rollouts:
            records.extend(parse_rollout(r, include_tools=include_tools))
        if not records:
            candidates = []
            for pattern in ("provider-events.jsonl", "notifications.jsonl"):
                candidates.extend(sorted(d.rglob(pattern)))
            for candidate in candidates:
                records = parse_turn_summaries(candidate)
                if records:
                    break
        # keep source order as the sequence; fill missing ts from session start
        store.clear_session(sid)
        store.put_session({
            "id": sid,
            "provider": provider,
            "project_path": project,
            "started_at": started,
            "ended_at": m.get("updatedAt"),
            "source": f"devlogs:{d.name}",
            "meta": {"manifest_provider": m.get("provider"), "rollout_files": [Path(r).name for r in rollouts]},
        })
        for seq, (role, kind, text, ts, ref) in enumerate(records, 1):
            store.insert_message(
                sid, seq, role, text, kind=kind, ts=ts or started or None,
                project_path=project, source="devlogs", source_ref=ref,
                meta={"orig_ts": ts} if ts is None else None,
            )
            summary["messages"] += 1
            summary[f"role_{role}"] += 1
            summary[f"kind_{kind}"] += 1
        summary["sessions"] += 1
        store.conn.commit()
        if progress and (i % 10 == 0 or i == len(ordered)):
            progress(f"[ingest] {i}/{len(ordered)} sessions, {summary['messages']} messages")
    summary["tape_tokens"] = 0
    if build_tape:
        tape_info = build_token_tape(store, tokenizer_path=tokenizer_path, progress=progress)
        summary["tape_tokens"] = tape_info.get("tokens", 0)
        summary["tape_bytes"] = tape_info.get("bytes", 0)
    return dict(summary)


def ingest_jsonl(store, path, *, default_project=None, session_id=None,
                 build_tape=False, tokenizer_path=None, progress=None):
    """Ingest generic JSONL rows with at least a text/content field."""
    path = Path(path).expanduser()
    groups = {}
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            sid = str(d.get("session_id") or session_id or f"jsonl:{path.stem}")
            role = str(d.get("role") or "user")
            text = d.get("text")
            if text is None:
                text = content_text(d.get("content"))
            if not text or not str(text).strip():
                continue
            ts = d.get("ts") or d.get("timestamp")
            project = d.get("project") or d.get("project_path") or default_project
            kind = d.get("kind") or "message"
            groups.setdefault(sid, {"project": project, "rows": []})
            groups[sid]["rows"].append((role, kind, str(text), ts, f"{path.name}:{lineno}", project))
            if project and not groups[sid]["project"]:
                groups[sid]["project"] = project
    summary = Counter()
    for sid, g in groups.items():
        store.clear_session(sid)
        rows = g["rows"]
        ts_list = [r[3] for r in rows if r[3]]
        store.put_session({
            "id": sid, "provider": "jsonl", "project_path": g["project"],
            "started_at": min(ts_list) if ts_list else None,
            "ended_at": max(ts_list) if ts_list else None,
            "source": str(path), "meta": {},
        })
        for seq, (role, kind, text, ts, ref, project) in enumerate(rows, 1):
            store.insert_message(sid, seq, role, text, kind=kind, ts=ts,
                                 project_path=project, source="jsonl", source_ref=ref)
            summary["messages"] += 1
            summary[f"role_{role}"] += 1
        summary["sessions"] += 1
        store.conn.commit()
    if build_tape:
        info = build_token_tape(store, tokenizer_path=tokenizer_path, progress=progress)
        summary["tape_tokens"] = info.get("tokens", 0)
        summary["tape_bytes"] = info.get("bytes", 0)
    return dict(summary)


def ingest_files(store, paths, *, project=None, chunk_chars=1200, overlap=150,
                 build_tape=False, tokenizer_path=None, progress=None):
    """Ingest plaintext / markdown files as chunked document messages."""
    from datetime import datetime, timezone

    summary = Counter()
    for path_str in paths:
        path = Path(path_str).expanduser().resolve()
        if path.is_dir():
            files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in (".md", ".txt", ".rst", ".py", ".json", ".csv"))
        else:
            files = [path]
        for fp in files:
            try:
                text = fp.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            if not text.strip():
                continue
            import hashlib

            sid = "file:" + hashlib.sha256(str(fp).encode()).hexdigest()[:16]
            ts = datetime.fromtimestamp(fp.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            proj = project or str(fp.parent)
            store.clear_session(sid)
            store.put_session({
                "id": sid, "provider": "files", "project_path": proj,
                "started_at": ts, "ended_at": ts, "source": str(fp),
                "meta": {"file": str(fp)},
            })
            step = max(1, chunk_chars - overlap)
            seq = 0
            for start in range(0, len(text), step):
                chunk = text[start : start + chunk_chars]
                if not chunk.strip():
                    continue
                seq += 1
                store.insert_message(
                    sid, seq, "document", chunk, kind="document_chunk", ts=ts,
                    project_path=proj, source="files", source_ref=f"{fp.name}:{start}",
                    meta={"file": str(fp), "offset": start},
                )
                summary["messages"] += 1
                if start + chunk_chars >= len(text):
                    break
            summary["sessions"] += 1
        store.conn.commit()
    if build_tape:
        info = build_token_tape(store, tokenizer_path=tokenizer_path, progress=progress,
                                roles=("user", "assistant", "document"))
        summary["tape_tokens"] = info.get("tokens", 0)
        summary["tape_bytes"] = info.get("bytes", 0)
    return dict(summary)


def _iso_from_epoch(v):
    try:
        return datetime.fromtimestamp(float(v), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return None


def _chatgpt_message_text(msg):
    content = msg.get("content") if isinstance(msg.get("content"), dict) else {}
    parts = content.get("parts")
    if isinstance(parts, list):
        out = []
        for p in parts:
            if isinstance(p, str):
                out.append(p)
            elif isinstance(p, dict):
                for k in ("text", "content"):
                    if isinstance(p.get(k), str):
                        out.append(p[k])
                        break
        return "\n".join(x for x in out if x)
    text = content.get("text")
    return text if isinstance(text, str) else ""


def ingest_chatgpt(store, path, *, default_project=None, build_tape=False,
                   tokenizer_path=None, limit=None, progress=None):
    """Ingest an OpenAI ChatGPT export ``conversations.json``."""
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    conversations = data.get("conversations") if isinstance(data, dict) else data
    if isinstance(conversations, dict):
        conversations = list(conversations.values())
    if not isinstance(conversations, list):
        raise ValueError("Expected a ChatGPT conversations.json list")
    summary = Counter()
    for ci, conv in enumerate(conversations[: int(limit)] if limit else conversations):
        cid = str(conv.get("id") or conv.get("conversation_id") or ci)
        sid = f"chatgpt:{cid}"
        title = conv.get("title") or default_project or "chatgpt"
        started = _iso_from_epoch(conv.get("create_time"))
        ended = _iso_from_epoch(conv.get("update_time"))
        mapping = conv.get("mapping") if isinstance(conv.get("mapping"), dict) else {}
        nodes = []
        if mapping:
            roots = [k for k, v in mapping.items() if isinstance(v, dict) and not v.get("parent")]
            roots.sort(key=lambda k: (mapping[k].get("message") or {}).get("create_time") or 0)
            seen = set()

            def walk(nid):
                if nid in seen or nid not in mapping:
                    return
                seen.add(nid)
                nodes.append(nid)
                node = mapping[nid]
                for child in node.get("children") or []:
                    walk(child)

            for r in roots:
                walk(r)
        else:
            # simpler format: explicit message list
            for m in conv.get("messages") or []:
                nodes.append(m)
        store.clear_session(sid)
        records = []
        for nid in nodes:
            if mapping and isinstance(nid, str) and nid in mapping:
                node = mapping[nid]
                msg = node.get("message") if isinstance(node, dict) else None
                if not isinstance(msg, dict):
                    continue
            else:
                msg = nid
            role = (msg.get("author") or {}).get("role") if isinstance(msg.get("author"), dict) else msg.get("role")
            if role not in ("user", "assistant"):
                continue
            text = _chatgpt_message_text(msg) if mapping else (msg.get("text") or _chatgpt_message_text(msg))
            if not text or not text.strip():
                continue
            ts = _iso_from_epoch(msg.get("create_time")) or started
            records.append((role, "message", text, ts, f"chatgpt:{cid}:{len(records)+1}"))
        if not records:
            continue
        store.put_session({
            "id": sid, "provider": "chatgpt", "project_path": title,
            "started_at": started, "ended_at": ended, "source": str(path),
            "meta": {"title": conv.get("title"), "conversation_id": cid},
        })
        for seq, (role, kind, text, ts, ref) in enumerate(records, 1):
            store.insert_message(sid, seq, role, text, kind=kind, ts=ts,
                                 project_path=title, source="chatgpt", source_ref=ref)
            summary["messages"] += 1
            summary[f"role_{role}"] += 1
        summary["sessions"] += 1
        store.conn.commit()
        if progress and (ci % 20 == 0):
            progress(f"[chatgpt] {ci + 1} conversations, {summary['messages']} messages")
    if build_tape:
        info = build_token_tape(store, tokenizer_path=tokenizer_path, progress=progress)
        summary["tape_tokens"] = info.get("tokens", 0)
        summary["tape_bytes"] = info.get("bytes", 0)
    return dict(summary)


def _find_tokenizer(path=None):
    candidate = Path(path or os.environ.get("MEMORY_TOKENIZER") or DEFAULT_TOKENIZER).expanduser()
    if not candidate.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at {candidate}. Set MEMORY_TOKENIZER or pass --tokenizer."
        )
    return candidate


def build_token_tape(store, *, tokenizer_path=None, roles=("user", "assistant"),
                     batch_size=128, progress=None):
    """Tokenize stored messages and build one exact, lossless token tape."""
    from tokenizers import Tokenizer

    tok_path = _find_tokenizer(tokenizer_path)
    tok = Tokenizer.from_file(str(tok_path))
    vocab = tok.get_vocab_size(with_added_tokens=True)
    if vocab > VOCAB:
        raise ValueError(
            f"Tape codec supports token IDs below {VOCAB}, tokenizer has {vocab}"
        )
    if len(roles) == 2 and set(roles) == {"user", "assistant"}:
        where = "role IN ('user','assistant')"
        params = ()
    else:
        marks = ",".join("?" for _ in roles)
        where = f"role IN ({marks})"
        params = tuple(roles)
    rows = store.conn.execute(
        f"SELECT id, text_sha, text_len FROM messages WHERE {where} ORDER BY id", params
    ).fetchall()
    ids = []
    spans = []  # (offset, length, message_id)
    offset = 0
    texts, meta = [], []

    def flush():
        nonlocal texts, meta, offset
        if not texts:
            return
        encs = tok.encode_batch(texts, add_special_tokens=False)
        for enc, (mid,) in zip(encs, meta, strict=True):
            seq = enc.ids
            spans.append((offset, len(seq), mid))
            ids.extend(seq)
            offset += len(seq)
        texts, meta = [], []

    for i, r in enumerate(rows, 1):
        text = store.get_text(r["text_sha"])
        texts.append(text)
        meta.append((r["id"],))
        if len(texts) >= batch_size:
            flush()
        if progress and i % 5000 == 0:
            progress(f"[tape] tokenized {i}/{len(rows)} messages, {offset} tokens")
    flush()
    if not ids:
        raise ValueError("No messages to encode")
    tape = Tape.build(ids)
    store.conn.execute("DELETE FROM token_tape")
    store.store_token_tape(tape.data, len(ids), str(tok_path))
    store.conn.execute(
        "UPDATE messages SET tape_offset = NULL, tape_len = NULL"
    )
    store.update_message_tape([(o, n, mid) for o, n, mid in spans])
    store.set_meta("tokenizer", str(tok_path))
    store.set_meta("tape_scope", ",".join(roles))
    store.conn.commit()
    return {
        "tokens": len(ids),
        "bytes": len(tape.data),
        "messages": len(spans),
        "tokenizer": str(tok_path),
        "bytes_per_token": len(tape.data) / len(ids),
    }


def tape_text(store, message_id):
    """Recover text by detokenizing a message's tape span (requires tokenizer)."""
    from tokenizers import Tokenizer

    m = store.message(message_id)
    tape_row = store.get_token_tape()
    if not m or m.get("tape_offset") is None or not tape_row:
        raise KeyError("Message has no tape span")
    tok_path = store.get_meta("tokenizer")
    tok = Tokenizer.from_file(tok_path)
    tape = Tape(tape_row["data"])
    start, n = m["tape_offset"], m["tape_len"]
    ids = []
    page_size = 65536
    p0, p1 = start // page_size, (start + n - 1) // page_size
    for p in range(p0, p1 + 1):
        ids.extend(tape.page(p))
    ids = ids[start - p0 * page_size : start - p0 * page_size + n]
    return tok.decode(ids, skip_special_tokens=False)
