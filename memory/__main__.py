"""Command-line interface for the KV Rebuild memory layer.

Examples:
    python -m memory --db memory_results/memory.sqlite3 ingest devlogs \
        --source /path/to/devlog-export
    python -m memory --db memory_results/memory.sqlite3 index
    python -m memory --db memory_results/memory.sqlite3 ask "What color code did we choose?"
    python -m memory --db memory_results/memory.sqlite3 search "color code" --top-k 5
    python -m memory --db memory_results/memory.sqlite3 open 42
    python -m memory --db memory_results/memory.sqlite3 mcp
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .answer import answer_question
from .eval import evaluate
from .index import build_embeddings
from .ingest import build_token_tape, ingest_chatgpt, ingest_devlogs, ingest_files, ingest_jsonl
from .mcp_server import serve as serve_mcp
from .retrieve import evidence_pack, search
from .store import MemoryStore

DEFAULT_DB = "~/.kv-rebuild-memory/memory.sqlite3"


def _db_default():
    return os.environ.get("MEMORY_DB") or DEFAULT_DB


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _progress(msg):
    print(msg, file=sys.stderr, flush=True)


def _add_filters(p):
    p.add_argument("--project", help="substring of project path")
    p.add_argument("--session-id", dest="session_id")
    p.add_argument("--as-of", dest="as_of", help="only evidence at or before this date/time")
    p.add_argument("--since", help="only evidence at or after this date/time")
    p.add_argument("--until", help="only evidence at or before this date/time")
    p.add_argument("--role", help="user, assistant, tool ...")


def _filter_kwargs(args):
    return {
        "project": args.project,
        "session_id": args.session_id,
        "as_of": args.as_of,
        "since": args.since,
        "until": args.until,
        "role": args.role,
    }


def cmd_stats(args):
    with MemoryStore(args.db) as store:
        st = store.stats()
        if args.verify:
            st["verify"] = store.verify(decode_tape=args.decode_tape)
        print(_json(st))


def cmd_verify(args):
    with MemoryStore(args.db) as store:
        out = store.verify(decode_tape=args.decode_tape)
        print(_json(out))
        return 0 if out["ok"] else 1


def cmd_projects(args):
    with MemoryStore(args.db) as store:
        rows = store.conn.execute(
            "SELECT project_path AS project, COUNT(*) AS messages, "
            "COUNT(DISTINCT session_id) AS sessions, MIN(ts) AS first_ts, MAX(ts) AS last_ts "
            "FROM messages GROUP BY project_path ORDER BY messages DESC"
        ).fetchall()
        print(_json([dict(r) for r in rows]))


def cmd_search(args):
    with MemoryStore(args.db) as store:
        results = search(
            store, args.query, top_k=args.top_k, max_text_chars=args.max_chars,
            **_filter_kwargs(args),
        )
        if args.neighbors:
            results = evidence_pack(store, results, neighbors=args.neighbors,
                                    max_chars=args.max_chars * args.top_k)
        if args.json:
            print(_json(results))
        else:
            if not results:
                print("No candidates found.")
            for r in results:
                mark = "~" if r.get("is_neighbor") else "*"
                print(
                    f"{mark} [M:{r['message_id']}] {r.get('ts') or 'date unknown'} | "
                    f"{r.get('project') or 'project unknown'} | {r['role']} | "
                    f"score={r.get('score')}"
                )
                print("   " + r["text"][: args.preview].replace("\n", " "))
    return 0


def cmd_ask(args):
    with MemoryStore(args.db) as store:
        out = answer_question(
            store, args.question, reader=args.reader, top_k=args.top_k,
            min_coverage=args.min_coverage, min_dense=args.min_dense,
            span_min_margin=args.span_min_margin,
            include_evidence=not args.no_evidence, **_filter_kwargs(args),
        )
        if args.json:
            print(_json(out))
        else:
            print(out["answer"])
            print(f"reader={out['reader']} confidence={out['confidence']} refused={out['refused']}")
            if out["citations"]:
                print("citations:", ", ".join(f"M:{x}" for x in out["citations"]))
    return 0


def cmd_open(args):
    with MemoryStore(args.db) as store:
        m = store.reopen(args.message_id)
        out = {
            "message_id": m["id"], "session_id": m["session_id"], "seq": m["seq"],
            "role": m["role"], "kind": m["kind"], "ts": m["ts"],
            "project": m["project_path"], "text_sha": m["text_sha"],
            "text": m["text"], "verified": True,
        }
        if args.json:
            print(_json(out))
        else:
            print(f"[M:{out['message_id']}] {out['ts']} {out['project']} {out['role']}")
            print(out["text"])
    return 0


def cmd_index(args):
    with MemoryStore(args.db) as store:
        out = build_embeddings(
            store, embedder=args.embedder, batch_size=args.batch_size,
            model_path=args.model_path, all_roles=args.all_roles,
            progress=_progress if not args.quiet else None,
        )
        print(_json(out))
    return 0


def cmd_eval(args):
    with MemoryStore(args.db) as store:
        out = evaluate(store, args.suite, top_k=args.top_k, reader=args.reader)
    if args.out:
        Path(args.out).write_text(_json(out), encoding="utf-8")
    if args.records:
        print(_json(out))
    else:
        print(_json(out["summary"]))
    return 0


def cmd_mcp(args):
    serve_mcp(os.path.expanduser(args.db))
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="python -m memory", description=__doc__)
    p.add_argument("--db", default=_db_default(), help=f"SQLite store path (default {DEFAULT_DB})")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create an empty store").set_defaults(func=lambda a: 0)

    ing = sub.add_parser("ingest", help="ingest histories")
    ing_sub = ing.add_subparsers(dest="ingest_kind", required=True)
    ap = ing_sub.add_parser("devlogs", help="ingest exported development-agent session logs (read-only)")
    ap.add_argument("--source", required=True, help="path to exported session-history directory")
    ap.add_argument("--include-tools", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-tape", action="store_true")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--quiet", action="store_true")
    jl = ing_sub.add_parser("jsonl", help="ingest generic JSONL rows")
    jl.add_argument("path")
    jl.add_argument("--project", default=None)
    jl.add_argument("--session-id", dest="session_id", default=None)
    jl.add_argument("--build-tape", action="store_true")
    jl.add_argument("--tokenizer", default=None)
    jl.add_argument("--quiet", action="store_true")
    cg = ing_sub.add_parser("chatgpt", help="ingest an OpenAI ChatGPT conversations.json export")
    cg.add_argument("--source", required=True)
    cg.add_argument("--project", default=None)
    cg.add_argument("--limit", type=int)
    cg.add_argument("--build-tape", action="store_true")
    cg.add_argument("--tokenizer", default=None)
    cg.add_argument("--quiet", action="store_true")
    fl = ing_sub.add_parser("files", help="ingest plaintext/markdown documents as chunks")
    fl.add_argument("paths", nargs="+")
    fl.add_argument("--project", default=None)
    fl.add_argument("--chunk-chars", type=int, default=1200)
    fl.add_argument("--overlap", type=int, default=150)
    fl.add_argument("--build-tape", action="store_true")
    fl.add_argument("--tokenizer", default=None)
    fl.add_argument("--quiet", action="store_true")

    ix = sub.add_parser("index", help="build dense embeddings")
    ix.add_argument("--embedder", default="hash", choices=["hash", "bge", "bge-onnx"])
    ix.add_argument("--model-path", default=None, help="BGE-small model directory")
    ix.add_argument("--batch-size", type=int, default=256)
    ix.add_argument("--all-roles", action="store_true")
    ix.add_argument("--quiet", action="store_true")

    st = sub.add_parser("stats", help="store statistics")
    st.add_argument("--verify", action="store_true")
    st.add_argument("--decode-tape", action="store_true")

    vf = sub.add_parser("verify", help="verify blob hashes and token tape")
    vf.add_argument("--decode-tape", action="store_true")

    sub.add_parser("projects", help="list projects").set_defaults(func=cmd_projects)

    se = sub.add_parser("search", help="hybrid retrieval with evidence metadata")
    se.add_argument("query")
    se.add_argument("--top-k", type=int, default=8)
    se.add_argument("--neighbors", type=int, default=0)
    se.add_argument("--max-chars", type=int, default=4000)
    se.add_argument("--preview", type=int, default=200)
    se.add_argument("--json", action="store_true")
    _add_filters(se)

    ak = sub.add_parser("ask", help="answer from memory with citations or refusal")
    ak.add_argument("question")
    ak.add_argument("--reader", default="auto", choices=["auto", "extractive", "openai", "span"])
    ak.add_argument("--top-k", type=int, default=8)
    ak.add_argument("--min-coverage", type=float, default=0.5)
    ak.add_argument("--min-dense", type=float, default=0.32)
    ak.add_argument("--span-min-margin", type=float, default=5.0)
    ak.add_argument("--no-evidence", action="store_true")
    ak.add_argument("--json", action="store_true")
    _add_filters(ak)

    op = sub.add_parser("open", help="reopen a message exactly by id")
    op.add_argument("message_id", type=int)
    op.add_argument("--json", action="store_true")

    ev = sub.add_parser("eval", help="evaluate on a JSONL suite")
    ev.add_argument("suite")
    ev.add_argument("--reader", default="extractive", choices=["extractive", "openai"])
    ev.add_argument("--top-k", type=int, default=8)
    ev.add_argument("--out", default=None)
    ev.add_argument("--records", action="store_true")

    mp = sub.add_parser("mcp", help="run MCP stdio server")
    mp.set_defaults(func=cmd_mcp)

    ing.set_defaults(func=cmd_ingest)
    ix.set_defaults(func=cmd_index)
    st.set_defaults(func=cmd_stats)
    vf.set_defaults(func=cmd_verify)
    se.set_defaults(func=cmd_search)
    ak.set_defaults(func=cmd_ask)
    op.set_defaults(func=cmd_open)
    ev.set_defaults(func=cmd_eval)
    return p


def cmd_ingest(args):
    with MemoryStore(args.db) as store:
        if args.ingest_kind == "devlogs":
            out = ingest_devlogs(
                store, args.source, include_tools=args.include_tools,
                limit=args.limit, build_tape=not args.no_tape,
                tokenizer_path=args.tokenizer,
                progress=None if args.quiet else _progress,
            )
        elif args.ingest_kind == "chatgpt":
            out = ingest_chatgpt(
                store, args.source, default_project=args.project,
                limit=args.limit, build_tape=args.build_tape,
                tokenizer_path=args.tokenizer,
                progress=None if args.quiet else _progress,
            )
        elif args.ingest_kind == "files":
            out = ingest_files(
                store, args.paths, project=args.project, chunk_chars=args.chunk_chars,
                overlap=args.overlap, build_tape=args.build_tape,
                tokenizer_path=args.tokenizer,
                progress=None if args.quiet else _progress,
            )
        else:
            out = ingest_jsonl(
                store, args.path, default_project=args.project,
                session_id=args.session_id, build_tape=args.build_tape,
                tokenizer_path=args.tokenizer,
                progress=None if args.quiet else _progress,
            )
        print(_json(out))
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.db = os.path.expanduser(args.db)
    if args.command == "init":
        with MemoryStore(args.db):
            pass
        print(_json({"db": args.db, "status": "initialized"}))
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
