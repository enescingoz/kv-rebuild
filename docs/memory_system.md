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

Optional semantic embeddings: BGE-small-en-v1.5 runs on CPU through MLX (it is
explicitly pinned to CPU so it does not compete with GPU jobs):

```bash
uv pip install --python .venv/bin/python -r memory/requirements-bge.txt
# model dir with config.json, model.safetensors, tokenizer.json
.venv/bin/python -m memory --db memory_results/memory.sqlite3 index \
  --embedder bge --model-path /path/to/bge-small-en-v1.5 --batch-size 32
```

Without the optional model, the deterministic hashing embedder is used. On
long multi-hundred-token turns, BGE on CPU costs on the order of 0.5 s/message;
for a 28k-message development log use the default hash index or run BGE when
the GPU is free. On short LoCoMo turns it indexed 5,882 messages in ~3.5 min.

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
| `ingest chatgpt --source PATH` | OpenAI ChatGPT export `conversations.json` (mapping trees) |
| `index [--embedder hash\|bge --model-path DIR]` | Build dense vectors (hash default; BGE-small CPU optional) |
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

### ChatGPT export importer

`ingest chatgpt --source conversations.json` walks the conversation mapping
tree, keeps `user`/`assistant` text turns, converts `create_time` epochs to UTC
ISO timestamps, and stores one session per conversation with the conversation
title as the project name. Other exports can be normalized to the generic JSONL
shape.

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
3. **Dense cosine** over 384-d hash or BGE-small-en-v1.5 embeddings (BGE query
   encoding uses its retrieval instruction prefix on CPU).
4. **Reciprocal rank fusion** + query-term coverage and exact code bonuses.
5. Filters are applied inside SQL: project substring, session id, role, and
   inclusive `since`/`as_of`/`until` timestamp bounds. Date-only bounds become
   start/end of day UTC.

The evidence pack groups each hit with adjacent turns (two before and after,
ordered toward the likely answer: forward after a user hit, backward before an
assistant hit) and marks neighbours with `is_neighbor`. Every message in the
pack carries an id, timestamp, project, role and text SHA. This is what lets a
matched old user question carry its assistant answer into the extractive output
and the agent prompt.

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

**Refusal gate:** confident when no named/coded specific term from the question
is missing (`missing_specific == []`) and either
`(all query terms covered OR exact code hit OR coverage ≥ min_coverage)` with
dense cosine ≥ `min_dense`, or dense cosine alone is very high
(`semantic_dense`, default 0.62). Defaults: `min_coverage=0.5`, `min_dense=0.32`.
Every response includes the `support` numbers so a refusal can be explained.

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
questions. With `--kind questions` it instead pairs old user requests with the
next assistant reply containing an identifier, so the question uses natural
user wording and cannot be answered by quoting its own text. Generated suites
contain private history text and must stay in an ignored directory such as
`memory_results/`.

## Public benchmark: LoCoMo evidence retrieval

`memory/benchmarks/locomo.py` ingests the public LoCoMo conversations
(10 conversations, 272 sessions, 5,882 turns, 1,986 questions) and measures
whether retrieved turns carry the labelled evidence `dia_id`. The dataset and
generated reports stay local and are not committed.

With BGE-small embeddings on CPU (`--embedder bge`, retrieval on every turn):

| Top-k | Any-evidence recall | All-evidence recall | Mean evidence recall | Any-evidence recall incl. ±1 neighbours | All-evidence recall incl. ±1 neighbours |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.6923 | 0.5906 | 0.6368 | 0.8278 | 0.7221 |
| 20 | 0.7503 | 0.6460 | 0.6948 | 0.8852 | 0.7820 |

Median search latency is ~33 ms per question (including BGE query encoding on
CPU). By category at top-20, single-hop evidence recall including neighbours is
0.9346 any / 0.9108 all; multi-hop is 0.7943 any / 0.2695 all; temporal is
0.8598 / 0.8069. LoCoMo contains questions whose evidence depends on images or
inference not present in the text (e.g., “what did X paint?”); no text-only
memory can retrieve those. Multi-hop remains the main open retrieval gap.

An extractive-reader baseline on the same questions (top-10) contains the
expected answer string for only 16.7% of the 1,542 answerable questions; it
refuses 15.7% of answerable and 18.0% of the 444 adversarial/unanswerable
questions. This shows why the intended interface is
`memory_search`/`memory_ask` returning evidence and citations for the calling
agent/reader, and why a stronger claim-verification refusal layer is still
needed.

Re-run:

```bash
.venv/bin/python -m memory.benchmarks.locomo build \
  --db memory_results/locomo.sqlite3 --data /path/to/locomo10.json --embedder bge
.venv/bin/python -m memory.benchmarks.locomo eval \
  --db memory_results/locomo.sqlite3 --data /path/to/locomo10.json --top-k 20
```

## Public benchmark: LongMemEval-S evidence retrieval

`memory/benchmarks/longmemeval.py` ingests the public cleaned LongMemEval-S
release into per-question histories and checks whether the labelled answer
sessions appear in the unique sessions surfaced by the top messages. The
dataset and generated reports are local/ignored and never committed.

A balanced 120-question subset (20 each of the six question types; 5,767
sessions, 59,562 messages) using the default hash embeddings + BM25 + trigram
(no BGE yet):

| Metric | Overall | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---:|---:|---:|---:|---:|---:|---:|
| Any answer session in top 5 sessions | 0.925 | 1.00 | 0.95 | 1.00 | 0.60 | 1.00 | 1.00 |
| Any answer session in top 10 sessions | 0.958 | 1.00 | 0.95 | 1.00 | 0.80 | 1.00 | 1.00 |
| All answer sessions in top 5 sessions | 0.800 | 1.00 | 0.40 | 1.00 | 0.60 | 1.00 | 0.80 |
| All answer sessions in top 10 sessions | 0.883 | 1.00 | 0.60 | 1.00 | 0.80 | 1.00 | 0.90 |

Median retrieval latency was ~0.20 s per question (message_k=50, dense scan over
59k rows). Multi-session aggregation (all-session recall) and preferences remain
the weaker categories; this is a balanced subset, not the full 500-question
benchmark, and measures evidence retrieval rather than answer generation.

```bash
.venv/bin/python -m memory.benchmarks.longmemeval build \
  --db memory_results/lme.sqlite3 --data /path/to/longmemeval_s_cleaned.json \
  --per-type 20 --embedder hash
.venv/bin/python -m memory.benchmarks.longmemeval eval \
  --db memory_results/lme.sqlite3 --data /path/to/longmemeval_s_cleaned.json \
  --per-type 20 --message-k 50
```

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
  semantic encoder; paraphrase-only queries can miss. BGE-small is available on
  CPU (`--embedder bge`) and improves the LoCoMo retrieval numbers above, but
  multi-hop questions remain a significant gap.
- Extractive answers are evidence quotes, not fluent synthesis. Use the
  OpenAI-compatible reader or let an agent read the evidence for natural
  answers.
- The old-fact suite is a retrieval/identifier benchmark on a private sample,
  and the LoCoMo run above measures evidence retrieval rather than official QA
  accuracy; official judge scores are still pending.
- Tool outputs and reasoning traces are excluded by default because they
  dominate raw log size. They can be stored with `--include-tools`; they are
  not part of the default token tape or embedding index.
- Deduplication merges identical texts within a session; occurrence counts are
  not preserved separately beyond the surviving message row.
- Raw archives are private. The store is not encrypted at rest by this layer;
  use an encrypted volume and keep `memory_results/` out of git.
