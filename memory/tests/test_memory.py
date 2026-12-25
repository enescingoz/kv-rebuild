import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from memory import MemoryStore, answer_question, build_embeddings, ingest_chatgpt, ingest_devlogs, ingest_files, ingest_jsonl
from memory.embed import HashingEmbedder
from memory.eval import evaluate
from memory.ingest import tape_text
from memory.mcp_server import handle_request, serve
from memory.retrieve import evidence_pack, search
from memory.tape import Tape, _pack, _unpack

TOKENIZER = Path(os.environ.get("MEMORY_TOKENIZER", "~/models/Qwen2.5-1.5B/tokenizer.json")).expanduser()
HAS_TOKENIZER = TOKENIZER.exists()


def add_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def sample_rows():
    return [
        {"session_id": "s1", "project": "demo/proj", "ts": "2026-01-10T10:00:00Z", "role": "user",
         "text": "What color code should we use for the dashboard project?"},
        {"session_id": "s1", "project": "demo/proj", "ts": "2026-01-10T10:01:00Z", "role": "assistant",
         "text": "Let's use color code 123456 for the dashboard."},
        {"session_id": "s2", "project": "demo/other", "ts": "2026-02-01T09:00:00Z", "role": "user",
         "text": "The cache limit for the service is 512 entries."},
        {"session_id": "s2", "project": "demo/other", "ts": "2026-02-01T09:01:00Z", "role": "assistant",
         "text": "Understood: cache limit 512 entries."},
    ]


class TapeTests(unittest.TestCase):
    def test_base_pack_roundtrip(self):
        ids = [0, 1, 2, 151935, 42, 65535, 123456]
        ids = (ids * 50)[:300]
        self.assertEqual(_unpack(_pack(ids), len(ids)), ids)

    def test_tape_roundtrip_crc_and_pages(self):
        ids = [i % 151936 for i in range(100)] + [7, 8, 9] * 1000
        tape = Tape.build(ids)
        self.assertEqual(tape.size, len(ids))
        self.assertEqual(tape.decode_all(), ids)
        self.assertEqual(tape.verify(), len(ids))
        # single page access matches
        self.assertEqual(tape.page(0), ids)
        # tamper with a stored CRC -> page checksum failure
        bad = bytearray(tape.data)
        bad[12 + 8] ^= 0x01  # HEADER.size + ENTRY crc field
        with self.assertRaises(ValueError):
            Tape(bytes(bad)).decode_all()
        # tamper with a page offset -> header validation failure
        bad = bytearray(tape.data)
        bad[12] ^= 0x01
        with self.assertRaises(ValueError):
            Tape(bytes(bad))


@unittest.skipUnless(HAS_TOKENIZER, "Qwen tokenizer missing")
class StoreAndRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = str(Path(self.tmp.name) / "test.sqlite3")
        self.fixture = Path(self.tmp.name) / "rows.jsonl"
        add_jsonl(self.fixture, sample_rows())
        with MemoryStore(self.db) as store:
            ingest_jsonl(store, self.fixture, build_tape=True, tokenizer_path=str(TOKENIZER))
            build_embeddings(store, embedder="hash")

    def test_stats_and_verify(self):
        with MemoryStore(self.db) as store:
            st = store.stats()
            self.assertEqual(st["messages"], 4)
            self.assertEqual(st["sessions"], 2)
            self.assertEqual(st["tape_messages_covered"], 4)
            self.assertGreater(st["tape_tokens"], 0)
            self.assertEqual(st["embeddings"][0]["n"], 4)
            v = store.verify(decode_tape=True)
            self.assertTrue(v["ok"], v)
            self.assertTrue(v["tape_ok"])

    def test_reopen_exact_and_tape_span(self):
        with MemoryStore(self.db) as store:
            rows = store.conn.execute("SELECT id, text_sha FROM messages ORDER BY id").fetchall()
            for r in rows:
                m = store.reopen(r["id"])
                self.assertEqual(m["text_sha"], r["text_sha"])
                self.assertTrue(m["text"])
            m = store.reopen(2)
            self.assertIn("123456", m["text"])
            # tape span decodes to the same tokenization of the message text
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(TOKENIZER))
            expected = tok.decode(tok.encode(m["text"], add_special_tokens=False).ids, skip_special_tokens=False)
            self.assertEqual(tape_text(store, 2), expected)

    def test_search_and_filters(self):
        with MemoryStore(self.db) as store:
            hits = search(store, "color code dashboard", top_k=3)
            self.assertTrue(hits)
            self.assertTrue(any("123456" in h["text"] for h in hits))
            self.assertTrue(all("score" in h for h in hits))
            # exact numeric code
            code = search(store, "123456", top_k=3)
            self.assertIn(2, [h["message_id"] for h in code])
            # project filter
            proj = search(store, "cache limit", top_k=5, project="demo/other")
            self.assertTrue(proj)
            self.assertTrue(all(h["project"] == "demo/other" for h in proj))
            # time filters
            before = search(store, "color code", top_k=5, as_of="2026-01-05")
            self.assertEqual(before, [])
            early = search(store, "color code", top_k=5, until="2026-01-10")
            self.assertTrue(early)
            after = search(store, "cache limit", top_k=5, since="2026-02-01")
            self.assertTrue(after)

    def test_answer_citations_and_refusal(self):
        with MemoryStore(self.db) as store:
            out = answer_question(store, "What color code did we choose for the dashboard?")
            self.assertFalse(out["refused"])
            self.assertIn("123456", out["answer"])
            self.assertIn(2, out["citations"])
            self.assertTrue(all(d["verified"] for d in out["citation_details"]))
            self.assertGreaterEqual(out["support"]["coverage"], 0.34)
            # unanswerable -> refusal, no citations
            no = answer_question(store, "What is the capital of France?")
            self.assertTrue(no["refused"])
            self.assertEqual(no["citations"], [])
            # as-of before the fact -> refusal
            old = answer_question(store, "What color code did we choose?", as_of="2026-01-05")
            self.assertTrue(old["refused"])
            # project filter mismatch -> refusal
            wrong = answer_question(store, "What color code did we choose?", project="demo/other")
            self.assertTrue(wrong["refused"])
            # a named entity absent from evidence is not guessed
            mars = answer_question(store, "What color code did we choose for the Mars project?")
            self.assertTrue(mars["refused"])
            self.assertIn("mars", mars["support"]["missing_specific"])

    def test_update_history_and_as_of(self):
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "updates.sqlite3")
            fixture = Path(td) / "updates.jsonl"
            add_jsonl(fixture, [
                {"session_id": "u1", "project": "demo/theme", "ts": "2026-01-01T10:00:00Z",
                 "role": "assistant", "text": "The launch color code is 111111."},
                {"session_id": "u2", "project": "demo/theme", "ts": "2026-03-01T10:00:00Z",
                 "role": "assistant", "text": "We changed the launch color code to 222222."},
                {"session_id": "u2", "project": "demo/theme", "ts": "2026-03-01T10:01:00Z",
                 "role": "user", "text": "Great, update the dashboard theme."},
            ])
            with MemoryStore(db) as store:
                ingest_jsonl(store, fixture, build_tape=False)
                build_embeddings(store, embedder="hash")
                feb = answer_question(store, "What is the launch color code?",
                                      project="demo/theme", as_of="2026-02-01")
                self.assertFalse(feb["refused"])
                self.assertIn("111111", feb["answer"])
                self.assertNotIn("222222", feb["answer"])
                apr = answer_question(store, "What is the launch color code?",
                                      project="demo/theme", as_of="2026-04-01")
                self.assertFalse(apr["refused"])
                self.assertIn("222222", apr["answer"])
                # context pack keeps all matched hits and adds neighbours
                pack = evidence_pack(store, search(store, "launch color code", top_k=2,
                                                   project="demo/theme"), neighbors=1)
                self.assertGreaterEqual(len(pack), 2)
                self.assertTrue(any(item.get("is_neighbor") for item in pack))

    def test_eval_harness(self):
        suite = [
            {"id": "q1", "question": "What color code did we choose for the dashboard?",
             "expected": "123456", "evidence": "123456", "answerable": True},
            {"id": "q2", "question": "What is the capital of France?", "answerable": False},
        ]
        with MemoryStore(self.db) as store:
            rep = evaluate(store, suite, reader="extractive")
        s = rep["summary"]
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["answerable"], 1)
        self.assertEqual(s["unanswerable"], 1)
        self.assertEqual(s["recall_at_k"], 1.0)
        self.assertEqual(s["answer_accuracy"], 1.0)
        self.assertEqual(s["correct_refusal_rate"], 1.0)
        self.assertEqual(s["false_refusal_rate"], 0.0)
        self.assertEqual(s["citation_support_rate"], 1.0)

    def test_mcp_protocol(self):
        with MemoryStore(self.db) as store:
            init = handle_request(store, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                          "params": {"protocolVersion": "2025-06-18"}})
            self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
            self.assertEqual(init["result"]["serverInfo"]["name"], "kv-rebuild-memory")
            tools = handle_request(store, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            names = {t["name"] for t in tools["result"]["tools"]}
            self.assertTrue({"memory_search", "memory_ask", "memory_open", "memory_stats", "memory_projects"} <= names)
            call = handle_request(store, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                          "params": {"name": "memory_search",
                                                     "arguments": {"query": "color code 123456"}}})
            self.assertFalse(call["result"]["isError"])
            payload = json.loads(call["result"]["content"][0]["text"])
            self.assertTrue(payload["results"])
            self.assertTrue(any("123456" in r["text"] for r in payload["results"]))
            ask = handle_request(store, {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                                         "params": {"name": "memory_ask",
                                                    "arguments": {"question": "What color code for dashboard?"}}})
            out = json.loads(ask["result"]["content"][0]["text"])
            self.assertFalse(out["refused"])
            opened = handle_request(store, {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                                            "params": {"name": "memory_open", "arguments": {"message_id": 2}}})
            m = json.loads(opened["result"]["content"][0]["text"])
            self.assertIn("123456", m["text"])
            self.assertTrue(m["verified"])
        # line-delimited JSON-RPC server loop
        lines = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "memory_stats", "arguments": {}}},
        ]
        stdin = io.StringIO("\n".join(json.dumps(x) for x in lines) + "\n")
        stdout = io.StringIO()
        with __import__("contextlib").redirect_stdout(io.StringIO()):
            pass
        # serve opens its own store; write nothing to real stdout
        serve(self.db, stdin=stdin, stdout=stdout)
        responses = [json.loads(x) for x in stdout.getvalue().splitlines() if x.strip()]
        self.assertEqual(len(responses), 2)  # notification has no response
        self.assertEqual(responses[0]["id"], 1)
        self.assertEqual(responses[1]["id"], 2)


class OpenAIMockHandler(BaseHTTPRequestHandler):
    mode = "cited"
    seen = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        OpenAIMockHandler.seen.append((self.path, self.headers.get("Authorization"), body))
        if OpenAIMockHandler.mode == "cited":
            content = "The dashboard color code is 123456 [M:2]."
        elif OpenAIMockHandler.mode == "uncited":
            content = "The dashboard color code is 123456."
        elif OpenAIMockHandler.mode == "judge_yes":
            content = '{"correct": true, "reason": "matches the reference"}'
        elif OpenAIMockHandler.mode == "judge_no":
            content = '{"correct": false, "reason": "wrong value"}'
        else:
            content = "INSUFFICIENT"
        payload = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@unittest.skipUnless(HAS_TOKENIZER, "Qwen tokenizer missing")
class OpenAIReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = str(Path(self.tmp.name) / "test.sqlite3")
        fixture = Path(self.tmp.name) / "rows.jsonl"
        add_jsonl(fixture, sample_rows())
        with MemoryStore(self.db) as store:
            ingest_jsonl(store, fixture, build_tape=False)
            build_embeddings(store, embedder="hash")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), OpenAIMockHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.env = {
            "MEMORY_READER_BASE_URL": f"http://127.0.0.1:{self.server.server_port}/v1",
            "MEMORY_READER_API_KEY": "test-key",
            "MEMORY_READER_MODEL": "test-model",
        }
        self.old = {k: os.environ.get(k) for k in self.env}
        os.environ.update(self.env)
        self.addCleanup(self._restore)

    def _restore(self):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_cited_answer(self):
        OpenAIMockHandler.mode = "cited"
        with MemoryStore(self.db) as store:
            out = answer_question(store, "What color code did we choose for the dashboard?", reader="openai")
        self.assertFalse(out["refused"])
        self.assertEqual(out["citations"], [2])
        self.assertIn("123456", out["answer"])
        path, auth, body = OpenAIMockHandler.seen[-1]
        self.assertEqual(auth, "Bearer test-key")
        self.assertTrue(path.endswith("/chat/completions"))
        self.assertEqual(body["model"], "test-model")
        prompt = body["messages"][1]["content"]
        self.assertIn("[M:2]", prompt)
        self.assertIn("123456", prompt)

    def test_uncited_answer_is_refused(self):
        OpenAIMockHandler.mode = "uncited"
        with MemoryStore(self.db) as store:
            out = answer_question(store, "What color code did we choose for the dashboard?", reader="openai")
        self.assertTrue(out["refused"])
        self.assertEqual(out["citations"], [])
        self.assertIn("123456", out.get("raw_answer", ""))

    def test_llm_judge_mock(self):
        from memory.judge import judge_answer, parse_verdict

        self.assertEqual(parse_verdict('{"correct": true, "reason": "ok"}')[0], True)
        self.assertEqual(parse_verdict('{"correct": false, "reason": "no"}')[0], False)
        OpenAIMockHandler.mode = "judge_yes"
        out = judge_answer("q?", "123456", "123456",
                           base_url=os.environ["MEMORY_READER_BASE_URL"],
                           api_key="test-key", model="judge-model")
        self.assertTrue(out["correct"])
        self.assertEqual(out["model"], "judge-model")
        OpenAIMockHandler.mode = "judge_no"
        out = judge_answer("q?", "123456", "999999",
                           base_url=os.environ["MEMORY_READER_BASE_URL"],
                           api_key="test-key", model="judge-model")
        self.assertFalse(out["correct"])


class DevLogFixtureTests(unittest.TestCase):
    def _write_rollout(self, path, duplicate=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        ts = "2026-11-01T10:00:00Z"
        ev_user = {"timestamp": ts, "type": "event_msg", "payload": {"type": "item_completed", "item": {
            "type": "UserMessage", "content": [{"type": "text", "text": "Remember the release token is ABC123."}]}}}
        ev_asst = {"timestamp": ts, "type": "event_msg", "payload": {"type": "item_completed", "item": {
            "type": "AgentMessage", "content": [{"type": "Text", "text": "Noted. Release token ABC123."}]}}}
        dupe_resp = {"timestamp": ts, "type": "response_item", "payload": {
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Remember the release token is ABC123."}]}}
        tool_call = {"timestamp": ts, "type": "response_item", "payload": {
            "type": "custom_tool_call", "input": "print('hi')"}}
        tool_out = {"timestamp": ts, "type": "response_item", "payload": {
            "type": "custom_tool_call_output", "output": "hi\n"}}
        rows = [ev_user, ev_asst, dupe_resp, tool_call, tool_out, dict(ev_user)]
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def _make_fixture(self, root):
        # Session A with rollout
        a = root / "sessions" / "sess-a"
        (a / "native" / "agent").mkdir(parents=True)
        (a / "inbox").mkdir(parents=True)
        (a / "manifest.json").write_text(json.dumps({
            "id": "sess-a", "provider": "agent", "projectPath": "/tmp/projA",
            "createdAt": "2026-11-01T09:59:00Z", "updatedAt": "2026-11-01T10:05:00Z"}))
        self._write_rollout(a / "native" / "agent" / "rollout-2026-11-01T10-00-00-abc.jsonl")
        # Session B only turn summaries
        b = root / "sessions" / "sess-b"
        (b / "inbox").mkdir(parents=True)
        (b / "manifest.json").write_text(json.dumps({
            "id": "sess-b", "provider": "agent", "projectPath": "/tmp/projB",
            "createdAt": "2026-10-20T09:00:00Z", "updatedAt": "2026-10-20T09:01:00Z"}))
        with open(b / "inbox" / "provider-events.jsonl", "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"input-messages": ["Plan the launch checklist."],
                                 "last-assistant-message": "The launch checklist is ready."}) + "\n")
            fh.write(json.dumps({"input-messages": ["Plan the launch checklist."],
                                 "last-assistant-message": "The launch checklist is ready."}) + "\n")
            fh.write(json.dumps({"input-messages": ["Use launch date 2026-12-01."],
                                 "last-assistant-message": "Noted launch date 2026-12-01."}) + "\n")

    def test_ingest_devlogs_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "devlog-export"
            self._make_fixture(root)
            db = str(Path(td) / "m.sqlite3")
            with MemoryStore(db) as store:
                out = ingest_devlogs(store, root, build_tape=False)
                self.assertEqual(out["sessions"], 2)
                # sess-a: 2 dialogue records (duplicate text/tool rows skipped);
                # sess-b: 4 unique fallback turn messages
                self.assertEqual(out["messages"], 6)
                sessions = {r["id"]: r for r in store.conn.execute("SELECT * FROM sessions")}
                self.assertEqual(sessions["sess-a"]["project_path"], "/tmp/projA")
                self.assertEqual(sessions["sess-b"]["started_at"], "2026-10-20T09:00:00Z")
                projA = search(store, "release token ABC123", top_k=5, project="/tmp/projA")
                self.assertTrue(any("ABC123" in h["text"] for h in projA))
                projB = search(store, "launch date 2026-12-01", top_k=5, project="/tmp/projB")
                self.assertTrue(any("2026-12-01" in h["text"] for h in projB))
                # tool events would be included only with --include-tools
                self.assertEqual(store.conn.execute("SELECT COUNT(*) FROM messages WHERE role='tool'").fetchone()[0], 0)
            db2 = str(Path(td) / "m2.sqlite3")
            with MemoryStore(db2) as store:
                out2 = ingest_devlogs(store, root, include_tools=True, build_tape=False)
                self.assertEqual(out2["messages"], 8)
                tools = store.conn.execute("SELECT kind, COUNT(*) FROM messages WHERE role='tool' GROUP BY kind").fetchall()
                self.assertEqual({r[0]: r[1] for r in tools}, {"tool_call": 1, "tool_output": 1})
                # tool output not embedded by default
                build_embeddings(store, embedder="hash")
                n_emb = store.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
                self.assertEqual(n_emb, 6)


class ChatGptImportTests(unittest.TestCase):
    def test_ingest_chatgpt_mapping(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "conversations.json"
            data = [{
                "id": "conv-1", "title": "Theme choices",
                "create_time": 1767175200.0, "update_time": 1767176400.0,
                "mapping": {
                    "root": {"id": "root", "parent": None, "children": ["u1"],
                             "message": None},
                    "u1": {"id": "u1", "parent": "root", "children": ["a1"],
                           "message": {"author": {"role": "user"}, "create_time": 1767175210.0,
                                       "content": {"content_type": "text", "parts": ["Use color code 778899 for the app."]}}},
                    "a1": {"id": "a1", "parent": "u1", "children": [],
                           "message": {"author": {"role": "assistant"}, "create_time": 1767175220.0,
                                       "content": {"content_type": "text", "parts": ["Got it: 778899."]}}},
                },
            }]
            path.write_text(json.dumps(data), encoding="utf-8")
            db = str(Path(td) / "chatgpt.sqlite3")
            with MemoryStore(db) as store:
                out = ingest_chatgpt(store, path)
                self.assertEqual(out["sessions"], 1)
                self.assertEqual(out["messages"], 2)
                build_embeddings(store, embedder="hash")
                ans = answer_question(store, "What color code did we use for the app?",
                                      project="Theme choices")
                self.assertFalse(ans["refused"])
                self.assertIn("778899", ans["answer"])
                self.assertTrue(any(d["role"] == "user" for d in ans["citation_details"]))


class FileImportTests(unittest.TestCase):
    def test_ingest_markdown_chunks(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "handbook.md"
            p.write_text("# Deployment\n\nThe production release key is ZX-7331.\n\nOther notes follow here.\n" * 20, encoding="utf-8")
            db = str(Path(td) / "files.sqlite3")
            with MemoryStore(db) as store:
                out = ingest_files(store, [str(p)], project="handbook")
                self.assertGreater(out["messages"], 1)
                build_embeddings(store, embedder="hash")
                ans = answer_question(store, "What is the production release key?", project="handbook")
                self.assertFalse(ans["refused"])
                self.assertIn("ZX-7331", ans["answer"])


if __name__ == "__main__":
    unittest.main()
