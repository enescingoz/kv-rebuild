"""Minimal Model Context Protocol (MCP) stdio server for the memory store.

Uses newline-delimited JSON-RPC 2.0 as defined by the MCP stdio transport.
Tools exposed:
  * memory_search      - hybrid retrieval with project/time/as-of filters
  * memory_ask         - answer with citations and refusal gate
  * memory_open        - reopen one message bit-exactly by message id
  * memory_stats       - store statistics
  * memory_projects    - list projects and session counts

No third-party dependency is needed.  Run ``python -m memory mcp --db PATH``.
"""

from __future__ import annotations

import json
import sys

from .answer import answer_question
from .retrieve import evidence_pack, search
from .store import MemoryStore

SERVER_INFO = {"name": "kv-rebuild-memory", "version": "0.1.0"}
PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "memory_search",
        "description": "Search long-term memory (hybrid BM25 + trigram + embeddings) and return cited evidence messages with project/time filters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 8},
                "project": {"type": "string"},
                "session_id": {"type": "string"},
                "as_of": {"type": "string", "description": "ISO date/time; only evidence at or before this time"},
                "since": {"type": "string"},
                "until": {"type": "string"},
                "role": {"type": "string"},
                "neighbors": {"type": "integer", "default": 4},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_ask",
        "description": "Answer a question from long-term memory with exact reopening citations and a refusal gate when evidence is insufficient.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "top_k": {"type": "integer", "default": 8},
                "project": {"type": "string"},
                "as_of": {"type": "string"},
                "since": {"type": "string"},
                "until": {"type": "string"},
                "role": {"type": "string"},
                "reader": {"type": "string", "enum": ["auto", "extractive", "openai", "span"], "default": "auto"},
            },
            "required": ["question"],
        },
    },
    {
        "name": "memory_open",
        "description": "Reopen one saved message exactly from the lossless blob store, verifying its SHA-256.",
        "inputSchema": {
            "type": "object",
            "properties": {"message_id": {"type": "integer"}},
            "required": ["message_id"],
        },
    },
    {
        "name": "memory_stats",
        "description": "Return counts, tape size, embedding coverage and integrity summary.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "memory_projects",
        "description": "List known projects with message/session counts and first/last timestamps.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _projects(store):
    rows = store.conn.execute(
        "SELECT project_path AS project, COUNT(*) AS messages, "
        "COUNT(DISTINCT session_id) AS sessions, MIN(ts) AS first_ts, MAX(ts) AS last_ts "
        "FROM messages GROUP BY project_path ORDER BY messages DESC"
    ).fetchall()
    return [dict(r) for r in rows]


def handle_request(store, req):
    """Handle one JSON-RPC request object; return response dict or None."""
    if not isinstance(req, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
    method = req.get("method")
    rid = req.get("id")
    params = req.get("params") or {}
    is_notification = "id" not in req
    if method == "notifications/initialized" or method == "notifications/cancelled":
        return None
    if method == "initialize":
        # Echo the client's protocol version if given so old/new clients accept it.
        version = params.get("protocolVersion") or PROTOCOL_VERSION
        return {"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
        }}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": rid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            result, is_error = _call_tool(store, name, args)
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": rid, "result": {
                "content": [{"type": "text", "text": f"Tool error: {exc}"}],
                "isError": True,
            }}
        payload = {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                   "isError": is_error}
        # Structured content is optional in MCP but useful for modern clients.
        payload["structuredContent"] = result
        return {"jsonrpc": "2.0", "id": rid, "result": payload}
    if is_notification:
        return None
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def _call_tool(store, name, args):
    if name == "memory_search":
        query = str(args.get("query", "")).strip()
        if not query:
            return {"error": "query is required"}, True
        res = search(
            store, query, top_k=int(args.get("top_k", 8)),
            project=args.get("project"), session_id=args.get("session_id"),
            as_of=args.get("as_of"), since=args.get("since"), until=args.get("until"),
            role=args.get("role"),
        )
        pack = evidence_pack(store, res, neighbors=int(args.get("neighbors", 4)), max_chars=16000)
        return {"query": query, "results": res, "evidence": pack}, False
    if name == "memory_ask":
        question = str(args.get("question", "")).strip()
        if not question:
            return {"error": "question is required"}, True
        out = answer_question(
            store, question, reader=args.get("reader", "auto"), top_k=int(args.get("top_k", 8)),
            project=args.get("project"), as_of=args.get("as_of"),
            since=args.get("since"), until=args.get("until"), role=args.get("role"),
        )
        return out, False
    if name == "memory_open":
        mid = int(args.get("message_id"))
        m = store.reopen(mid)
        return {
            "message_id": m["id"], "session_id": m["session_id"], "seq": m["seq"],
            "role": m["role"], "kind": m["kind"], "ts": m["ts"],
            "project": m["project_path"], "text": m["text"],
            "text_sha": m["text_sha"], "verified": True,
        }, False
    if name == "memory_stats":
        st = store.stats()
        st["verify"] = store.verify()
        return st, False
    if name == "memory_projects":
        return {"projects": _projects(store)}, False
    return {"error": f"Unknown tool: {name}"}, True


def serve(db_path, stdin=None, stdout=None):
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    with MemoryStore(db_path) as store:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception as exc:
                resp = {"jsonrpc": "2.0", "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"}}
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()
                continue
            # Basic support for JSON-RPC batches.
            if isinstance(req, list):
                resps = [r for r in (handle_request(store, r) for r in req) if r is not None]
                if resps:
                    stdout.write(json.dumps(resps, ensure_ascii=False) + "\n")
                    stdout.flush()
                continue
            resp = handle_request(store, req)
            if resp is not None:
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()
