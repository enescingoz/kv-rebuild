# Verifiable long-term memory layer

A local, lossless memory store and retrieval layer built on KV Rebuild's
verifiability ideas: keep every original turn, store a bit-exact token tape,
index it for hybrid search, reopen every citation from the source blob, and
refuse when the evidence is not there.

This is **Goal 1** work. It lives in its own branch (`goal/memory`) and does
not depend on or modify the full-attention experiments.

## Why this is different from summary-memory apps

- **No information loss:** raw text is stored as content-addressed compressed
  blobs (SHA-256) and every dialogue token is also stored in a lossless token
  tape with per-page CRC32.
- **Every citation reopens:** `memory_open <id>` decompresses the original
  message, checks its SHA-256, and returns the exact text.
- **Explicit refusal:** a support gate combines query-term coverage, exact
  code/number matches, and dense similarity. Weak evidence returns an explicit
  refusal instead of a guess.
- **Time travel:** `--as-of`, `--since`, `--until` filter evidence by its
  timestamp before ranking.
- **Local-first:** SQLite + local embeddings, no telemetry and no required
  cloud service. An optional OpenAI-compatible reader can be enabled when a
  stronger synthesis model is desired.

## Requirements

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r memory/requirements.txt
```

`numpy` and `tokenizers==0.23.3` are needed for embeddings and the Qwen token
tape. The core text/blob store, FTS/trigram search, MCP server, and CLI run on
the Python standard library otherwise. The token tape needs a Qwen2.5 tokenizer
(default `~/models/Qwen2.5-1.5B/tokenizer.json`, override with `--tokenizer` or
`MEMORY_TOKENIZER`).

## Quick start

```bash
# Ingest a private development-log export (read-only; dialogue only + token tape)
.venv/bin/python -m memory --db memory_results/memory.sqlite3 \
  ingest devlogs --source /path/to/devlog-export

# Build local dense vectors
.venv/bin/python -m memory --db memory_results/memory.sqlite3 index

# Verify blobs and the token tape
.venv/bin/python -m memory --db memory_results/memory.sqlite3 verify --decode-tape

# Search and ask
.venv/bin/python -m memory --db memory_results/memory.sqlite3 \
  search "color code" --top-k 5
.venv/bin/python -m memory --db memory_results/memory.sqlite3 \
  ask "What color code did we choose for the dashboard?"

# Reopen the exact original message
.venv/bin/python -m memory --db memory_results/memory.sqlite3 open 42

# Run as an MCP stdio server (for agent clients)
.venv/bin/python -m memory --db memory_results/memory.sqlite3 mcp

# Local old-fact evaluation (suite contains private text; keep it ignored)
.venv/bin/python -m memory.old_facts --db memory_results/memory.sqlite3 \
  --out memory_results/old_suite.jsonl
.venv/bin/python -m memory --db memory_results/memory.sqlite3 \
  eval memory_results/old_suite.jsonl --top-k 8
```

Try the test suite:

```bash
.venv/bin/python -m unittest discover -s memory/tests -v
```

Never commit real histories, SQLite databases, generated suites or exports.
`memory_results/` and common database/JSONL extensions are git-ignored.

## CLI summary

| Command | Purpose |
|---|---|
| `ingest devlogs --source DIR` | Read a development-log session export (read-only); extracts dialogue from rollout JSONL events and falls back to turn-summary JSONL |
| `ingest jsonl PATH` | Generic JSONL rows (`session_id`, `project`, `ts`, `role`, `text`) |
| `index [--embedder hash]` | Build dense vectors (`hash384-v1` default) |
| `search QUERY [--project --as-of --since --until --role]` | Hybrid BM25 + trigram + dense results with filters |
| `ask QUESTION [--reader auto\|extractive\|openai]` | Answer with reopened citations or refuse |
| `open ID` | Verify SHA-256 and reopen one exact message |
| `stats`, `verify`, `projects` | Store accounting and integrity checks |
| `mcp` | Newline-delimited JSON-RPC MCP stdio server |
| `eval SUITE` | Recall@k, answer accuracy, refusals, citation support, latency |

### Development-log importer details

- Reads each exported session directory: `manifest.json` (`projectPath`,
  timestamps), plus any `rollout-*.jsonl` event files.
- Extracts `event_msg/item_completed` `UserMessage` and `AgentMessage` items
  as dialogue. `response_item` user/assistant messages fill gaps when the event
  stream lacks them; duplicate texts are merged within a session.
- Sessions without a rollout fall back to `provider-events.jsonl` or
  `notifications.jsonl` turn summaries (`input-messages`,
  `last-assistant-message`).
- Tool calls and outputs are opt-in with `--include-tools` (stored as
  `role=tool`, `kind=tool_call|tool_output`; BM25/trigram searchable but not
  embedded by default).
- Duplicate turn texts are deduplicated per session by `(role, text hash)`.
  Empty session shells (no recorded turns) are stored as sessions only.

## Data model

SQLite tables:

- `blobs(sha, codec, data, raw_bytes, raw_chars)` — zlib-compressed exact UTF-8
  text keyed by SHA-256 of the uncompressed bytes.
- `sessions(id, provider, project_path, started_at, ended_at, source, meta)`.
- `messages(id, session_id, seq, role, kind, ts, project_path, text_sha,
  text_len, tape_offset, tape_len, source, source_ref, meta)` — provenance and
  token-tape spans.
- `token_tape(id=1, sha, data, n_tokens, tokenizer)` — one lossless Qwen token
  tape for the store. Page format and CRC are compatible with KV Rebuild's
  `cone.py` tape (BZip2 on three-byte IDs, fixed base-V packing for
  incompressible pages).
- `embeddings(message_id, model, dim, vec)` — little-endian float16 vectors.
- `fts` (contentless FTS5, porter unicode61) and `fts_tri` (contentless FTS5,
  trigram) — lexical and substring indexes.
- `meta` — schema version, embedder name, tokenizer path.

## Retrieval

1. **BM25** over FTS5 for names, words, dates and codes.
2. **Trigram** FTS5 for substring/identifier matching (e.g. `123456`,
   `CTR-8841-992B`).
3. **Dense cosine** over 384-d hash embeddings.
4. **Reciprocal rank fusion** + query-term coverage and exact code bonuses.
5. Filters are applied inside SQL: project substring, session id, role, and
   inclusive `since`/`as_of`/`until` timestamp bounds. Date-only bounds become
   start/end of day UTC.

The evidence pack adds one neighbouring message on each side when the character
budget allows and marks neighbours with `is_neighbor`. Every message in the
pack carries an id, timestamp, project, role and text SHA.

## Readers and refusal

- `extractive` (default, no model): returns short quoted evidence snippets
  with `[M:<id> · timestamp · project]` tags. It never synthesizes prose. It
  picks the densest query-term window in a long message so the evidence
  snippet contains the matching fact.
- `openai`: any OpenAI-compatible `/chat/completions` endpoint, configured by
  `MEMORY_READER_BASE_URL`, `MEMORY_READER_API_KEY`, `MEMORY_READER_MODEL`.
  The model receives only the evidence pack, must cite `[M:<id>]` tags, and is
  instructed to reply `INSUFFICIENT` when evidence is missing. Citations not
  present in the pack are discarded; uncited or insufficient answers become a
  refusal (raw model text is preserved in `raw_answer` for audit). A mock
  server exercises this path in the tests.
- `auto`: uses `openai` only when the environment variables are configured,
  otherwise `extractive`.

**Refusal gate:** confident when `(all query terms covered OR exact code hit
OR coverage ≥ min_coverage)` **and** (if dense vectors exist) best dense cosine
≥ `min_dense`. Defaults are `min_coverage=0.5`, `min_dense=0.32`; both are
exposed in `answer_question`. Every response includes the `support` numbers so
a refusal can be explained.

## MCP tools

`python -m memory --db ... mcp` speaks newline-delimited JSON-RPC 2.0 and
exposes:

- `memory_search` — query + optional `project`, `session_id`, `as_of`, `since`,
  `until`, `role`, `top_k`, `neighbors`.
- `memory_ask` — question + filters + `reader`; returns answer, citations and
  refusal status.
- `memory_open` — exact byte-verified message text by id.
- `memory_stats` — counts, tape bytes, embedding coverage, integrity summary.
- `memory_projects` — project list with message/session counts and dates.

The server returns both text content and `structuredContent` for each tool.

## Evaluation

`memory.eval` reads a JSONL suite:

```json
{"id":"q1","question":"What color code did we choose?","expected":"123456","evidence":"123456","answerable":true}
{"id":"q2","question":"What is the capital of France?","answerable":false}
```

Optional `filters` apply `project`, `session_id`, `as_of`, `since`, `until`,
`role`. Metrics: recall@k (expected evidence in top-k messages), exact
substring answer accuracy, correct refusal rate on unanswerable rows, false
refusal rate, citation-present rate, citation-support rate, median search and
answer latency.

`memory.old_facts` builds a private local suite from the oldest fraction of
assistant messages by masking a code/number-like identifier in an excerpt and
asking for the exact missing value; it adds four deliberately unanswerable
questions. Generated suites contain private history text and must stay in an
ignored directory such as `memory_results/`.

## Benchmark snapshot

On a private ~3-month local development-log sample, dialogue only (28,675
messages; 8,221,776 tokens): 3,043,801-byte token tape, 18.05 MB compressed
text blobs, ~176–185 MB SQLite database including FTS and 384-d vectors;
ingest ~50 s, index ~69 s. `verify --decode-tape` passes. A private local
old-fact suite (25 masked-code items from the oldest 30% plus 4 unanswerable
items) scored recall@8 1.00, answer accuracy 1.00, correct refusal 1.00, false
refusal 0.00, citation support 1.00, median answer ~0.29 s. No history content
or project details are included in this repository. See
[`status-memory.md`](status-memory.md) for caveats.

## Limitations

- The default hash embedder is a lexical/subword baseline, not a trained
  semantic encoder; paraphrase-only queries can miss. BGE-small is available
  as an optional hook but needs MLX/GPU and was not run while the Goal 2 build
  was using the GPU.
- Extractive answers are evidence quotes, not fluent synthesis. Use the
  OpenAI-compatible reader or let an agent read the evidence for natural
  answers.
- The old-fact suite is a retrieval/identifier benchmark on a private sample,
  not an official LongMemEval/LoCoMo score yet.
- Tool outputs and reasoning traces are excluded by default because they
  dominate raw log size. They can be stored with `--include-tools`; they are
  not part of the default token tape or embedding index.
- Deduplication merges identical texts within a session; occurrence counts are
  not preserved separately beyond the surviving message row.
- Raw archives are private. The store is not encrypted at rest by this layer;
  use an encrypted volume and keep `memory_results/` out of git.
