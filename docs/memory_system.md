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

Optional semantic embeddings: BGE-small-en-v1.5 can run in two ways:

```bash
# Fast CPU ONNX (recommended for large histories; needs model.onnx or
# model_quantized.onnx + tokenizer.json in the model directory)
uv pip install --python .venv/bin/python -r memory/requirements-onnx.txt
.venv/bin/python -m memory --db memory_results/memory.sqlite3 index \
  --embedder bge-onnx --model-path /path/to/bge-onnx-dir --batch-size 128

# MLX CPU path (no ONNX; model.safetensors + tokenizer.json)
uv pip install --python .venv/bin/python -r memory/requirements-bge.txt
.venv/bin/python -m memory --db memory_results/memory.sqlite3 index \
  --embedder bge --model-path /path/to/bge-small-dir --batch-size 32
```

Without an optional model, the deterministic hashing embedder is used. The
ONNX path truncates long documents to 128 tokens and uses 4 CPU threads; on
short LoCoMo turns it indexed 5,882 messages in ~2 min. The MLX path is slower
on long CPU sequences (~0.5 s/message for long turns). Both use the BGE query
instruction prefix.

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
| `ingest files PATH...` | Plaintext / markdown / code files as overlapping document chunks |
| `index [--embedder hash\|bge\|bge-onnx --model-path DIR]` | Build dense vectors (hash default; BGE-small MLX or ONNX CPU optional) |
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

### Document / notes importer

`ingest files PATH...` reads plaintext, markdown, reStructuredText, Python,
JSON and CSV files (or directories) as overlapping chunks (default 1,200
characters with 150 character overlap), one session per file, with the file
modification time as UTC timestamp and the file's parent directory (or
`--project`) as project. Chunk messages use `role=document` and are included in
the default embedding pass. This extends the memory layer beyond agent chats
to handbooks, notes and research documents.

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

The evidence pack groups each hit with adjacent turns (four before and after,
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

Optional answer-quality judge adapter (`memory/judge.py`): `judge_answer` and
`judge_suite` call an OpenAI-compatible endpoint with a pinned judge prompt
(question, reference answer, candidate answer → JSON correct/reason). Set
`MEMORY_JUDGE_BASE_URL`, `MEMORY_JUDGE_API_KEY`, `MEMORY_JUDGE_MODEL`; raw
verdict text is preserved for audit. A local mock server tests the path; an
official external judge run still requires credentials and a strong reader.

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

With BGE-small embeddings on CPU (ONNX quantized, 128-token truncation,
`--embedder bge-onnx`, retrieval on every turn), context recall is measured
with the default ±4-turn evidence window:

| Top-k | Any evidence direct | All evidence direct | Any incl. ±4 turns | All incl. ±4 turns | Mean evidence incl. ±4 turns |
|---:|---:|---:|---:|---:|---:|
| 20 | 0.7528 | 0.6485 | **0.9431** | **0.8615** | **0.9036** |

Median search latency is ~49 ms per question. By category at top-20 (context
window): single-hop recall is 0.9786 any / 0.9762 all; temporal 0.9283 /
0.9097; multi-hop is 0.8972 any / 0.4149 all (improved from 0.27 all at
±1 context window). LoCoMo contains questions whose evidence depends on images
or inference not present in the text (e.g., “what did X paint?”); no text-only
memory can retrieve those. Multi-hop remains the hardest category.

An extractive-reader baseline on the same questions (top-10) contains the
expected answer string for only 16.7% of the 1,542 answerable questions; it
refuses 15.7% of answerable and 18.0% of the 444 adversarial/unanswerable
questions. This shows why the intended interface is
`memory_search`/`memory_ask` returning evidence and citations for the calling
agent/reader, and why a stronger claim-verification refusal layer is still
needed. An optional local span reader (`--reader span`, MiniLM SQuAD2 on CPU) is
also provided; on LoCoMo its margins did not separate answerable from
adversarial questions, so it is an experimental extractive helper, not a
solution to adversarial refusal.

Re-run:

```bash
.venv/bin/python -m memory.benchmarks.locomo build \
  --db memory_results/locomo.sqlite3 --data /path/to/locomo10.json --embedder bge-onnx \
  --model-path /path/to/bge-onnx-dir
.venv/bin/python -m memory.benchmarks.locomo eval \
  --db memory_results/locomo.sqlite3 --data /path/to/locomo10.json --top-k 20
```

## Public benchmark: LongMemEval-S evidence retrieval (full 500 questions)

`memory/benchmarks/longmemeval.py` ingests the public cleaned LongMemEval-S
release into per-question histories and checks whether the labelled answer
sessions appear in the unique sessions surfaced by the top messages. The
dataset and generated reports are local/ignored and never committed.

Full 500-question run (23,867 sessions, 246,738 messages; default hash
embeddings + BM25 + trigram, no BGE):

| Metric | Overall | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---:|---:|---:|---:|---:|---:|---:|
| Any answer session in top 5 sessions | 0.952 | 1.00 | 0.955 | 1.00 | 0.700 | 0.986 | 0.940 |
| Any answer session in top 10 sessions | 0.980 | 1.00 | 0.985 | 1.00 | 0.867 | 1.00 | 0.970 |
| All answer sessions in top 5 sessions | 0.828 | 0.962 | 0.669 | 1.00 | 0.700 | 0.986 | 0.782 |
| All answer sessions in top 10 sessions | 0.900 | 0.974 | 0.827 | 1.00 | 0.867 | 1.00 | 0.842 |

Median retrieval latency was ~0.33 s per question (message_k=50 over 246k
messages). Preferences and multi-session aggregation are the weaker
categories; this measures evidence retrieval rather than answer generation.

```bash
.venv/bin/python -m memory.benchmarks.longmemeval build \
  --db memory_results/lme_full.sqlite3 --data /path/to/longmemeval_s_cleaned.json \
  --per-type 0 --embedder hash
.venv/bin/python -m memory.benchmarks.longmemeval eval \
  --db memory_results/lme_full.sqlite3 --data /path/to/longmemeval_s_cleaned.json \
  --per-type 0 --message-k 50
```

An earlier balanced 120-question subset (20 per type; 5,767 sessions, 59,562
messages) scored recall@10 any 0.958 / all 0.883 and recall@5 any 0.925 / all
0.800 with the same setup.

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

## Strong-reader evaluation through Codex CLI (public benchmarks only)

`memory/benchmarks/codex_eval.py` turns public benchmark questions and local
memory evidence packs into batched prompts for a logged-in Codex CLI
(`codex exec`), parses answers/citations, and grades them with a separate
batched LLM judge call. It is **only for public datasets** (LoCoMo,
LongMemEval-S); never point it at a private memory store, because prompts are
sent to the external subscription. Reference answers are excluded from reader
prompts; judge prompts contain question + reference + candidate answer.

```bash
# prepare public evidence packs (LoCoMo wider pack)
.venv/bin/python -m memory.benchmarks.codex_eval prepare --benchmark locomo \
  --db memory_results/locomo.sqlite3 --data memory_results/locomo10.json \
  --out memory_results/locomo_codex_prepared_wide.jsonl --top-k 12 --neighbors 4 \
  --max-evidence-chars 6000
# LongMemEval hybrid session-diverse evidence pack + question_date in prompt
.venv/bin/python -m memory.benchmarks.codex_eval prepare --benchmark longmemeval \
  --db memory_results/lme_full.sqlite3 \
  --data memory_results/longmemeval_s_cleaned.json \
  --out memory_results/lme_codex_prepared_hybrid.jsonl \
  --session-diverse --top-k 12 --neighbors 2 --max-sessions 14 \
  --base-evidence-chars 10000 --max-evidence-chars 22000 \
  --session-user-chars 1200 --session-user-message-chars 350
# strong reader (batched); --resume continues after interruption,
# --offset/--limit allow parallel shards
.venv/bin/python -m memory.benchmarks.codex_eval answer \
  --in memory_results/locomo_codex_prepared.jsonl \
  --out memory_results/locomo_codex_answers.jsonl --batch-size 25 --resume
# LLM judge for free-form QA (optional separate model)
.venv/bin/python -m memory.benchmarks.codex_eval judge \
  --prepared ... --answers ... --out ... --batch-size 50 --model gpt-6.2-sol --resume
.venv/bin/python -m memory.benchmarks.codex_eval report \
  --prepared ... --answers ... --judged ... --out ...
```

The report includes judge correctness, exact/reference containment and token
F1, refusal rate and citation validity. The hybrid LongMemEval pack keeps a
10k-char base evidence pack for depth and appends all short user turns (capped
at 1.2k chars per session) for up to 14 candidate sessions, 22k total; the
reader prompt also supplies each question's `question_date` so relative time
questions can use evidence dates. Since both reader and judge come from the
same Codex subscription, treat the LLM-judge score as a strong-reader
milestone, not an independent leaderboard submission; exact/F1 are
deterministic cross-checks.

Observed on public benchmarks (Codex CLI subscription reader and batched LLM
judge; evidence packs built from this memory layer):

- LongMemEval-S full 500 with user-turn digest hybrid evidence (10k-char base
  plus per-session user turns, 22k total, `question_date` supplied): **85.6%
  LLM-judge correct** (428/500; refusal 14.4%, mean token F1 0.514), up from
  71.2% with short extra-session snippets and 63.6% with the flat 12k-char
  pack. Expected-session coverage 0.957. A separate Codex judge model
  (`gpt-6.2-sol`) scored **84.4%** on the same answers.
- LoCoMo full 1,986 with wider evidence (top-12 ±4, 6k chars): **71.8%
  LLM-judge correct** (1,107/1,542 judged), mean token F1 **0.428**, valid
  citations 69.1%, refusal 29.1% overall, and **93.3% refusal on the 446
  adversarial questions** (10.5% false refusals on answerable questions).
  Judge accuracy by category: multi-hop 37.9%, temporal 71.3%, open-domain
  42.7%, single-hop 86.6%. The previous compact pack (top-6 ±2, 3.2k chars)
  scored 66.6% judge / 0.403 F1. A separate Codex judge model (`gpt-6.2-sol`)
  scored **71.7%** on the same answers.

Private history is never sent to the subscription; only public benchmark
questions/evidence packs are used.

## Public benchmark: MemoryAgentBench (all 3,671 QAs covered)

`memory/benchmarks/memoryagentbench.py` ingests public MemoryAgentBench
contexts (large raw contexts chunked into ~1.5k-char overlapping chunks,
FactConsolidation numbered facts as individual documents, and ICL examples as
labelled documents), prepares retrieval evidence packs, optionally asks the
public-data-only Codex reader for concise answers, and scores with the
benchmark's DensePhrases-style normalization (exact match, substring exact
match, token F1, EventQA recall). Optional dependency:
`memory/requirements-mabench.txt` (`pyarrow`).

`memory/benchmarks/infbench_sum.py` handles the 100 long-range book-summary
items: it samples 30 evenly spaced chunks per book, asks the public-data-only
Codex CLI for a plot/character summary and grades it with a simplified combined
Codex judge for fluency, key-point recall and sentence precision (the official
benchmark uses three separate GPT-4o judge calls, so this score is an
approximation).

```bash
# public parquet files live in an ignored local directory
.venv/bin/python -m memory.benchmarks.memoryagentbench ingest \
  --data-dir memory_results/memoryagentbench/data --db memory_results/mabench.sqlite3 \
  --sources ruler_qa,factconsolidation,detective_qa,icl_
.venv/bin/python -m memory.benchmarks.memoryagentbench prepare \
  --db memory_results/mabench.sqlite3 --data-dir memory_results/memoryagentbench/data \
  --sources ruler_qa --out memory_results/mab_ruler_prepared.jsonl
.venv/bin/python -m memory.benchmarks.memoryagentbench answer \
  --in memory_results/mab_ruler_prepared.jsonl --out memory_results/mab_ruler_answers.jsonl \
  --batch-size 10 --resume
.venv/bin/python -m memory.benchmarks.memoryagentbench report \
  --prepared memory_results/mab_ruler_prepared.jsonl \
  --answers memory_results/mab_ruler_answers.jsonl --out memory_results/mab_ruler_report.json
# long-range summaries (30 chunks/book + simplified Codex judge)
.venv/bin/python -m memory.benchmarks.infbench_sum prepare \
  --data-dir memory_results/memoryagentbench/data \
  --out memory_results/mab_infbench_prepared.jsonl --chunks-per-book 30
.venv/bin/python -m memory.benchmarks.infbench_sum generate \
  --in memory_results/mab_infbench_prepared.jsonl \
  --out memory_results/mab_infbench_answers.jsonl --resume
.venv/bin/python -m memory.benchmarks.infbench_sum judge \
  --prepared memory_results/mab_infbench_prepared.jsonl \
  --answers memory_results/mab_infbench_answers.jsonl \
  --out memory_results/mab_infbench_judged.jsonl --resume
.venv/bin/python -m memory.benchmarks.infbench_sum report \
  --judged memory_results/mab_infbench_judged.jsonl --out memory_results/mab_infbench_report.json
```

Observed direct runs use hash+BM25/trigram retrieval (no BGE indexing for the
large MABench stores) and the Codex reader on public data only. The combined
extraction/QA cells (3,071 questions) scored substring exact match **0.857** /
exact 0.849 / mean F1 0.857; the mapped 300 `longmemeval_s*` questions from the
full LongMemEval run scored substring 0.553 and LLM-judge 0.863; and
`recsys_redial` (200 recommendation questions) scored recall@1 0.061 / recall@5
0.121 / recall@10 0.179 using normalized exact title matching against
`entity2id.json` (`report --entity-map ...`; the official scorer uses nearest
edit-distance matching, so the recsys number is not directly comparable).
Ranking more top context chunks instead of spending budget on adjacent
neighbours improved RULER-QA substring EM 0.610 → 0.760 and detective QA
0.620 → 0.817. EventQA used a tighter `--context-top-k 6
--context-evidence-chars 4000` budget.

| MemoryAgentBench cell | Questions | Substring EM | Exact EM | Mean F1 | Notes |
|---|---:|---:|---:|---:|---|
| EventQA (full + 64k + 128k) | 1,500 | 0.959 | 0.959 | 0.959 | 0.934 / 0.982 / 0.960 |
| RULER-QA (qa1 + qa2) | 200 | 0.760 | 0.645 | 0.753 | qa1 0.950, qa2 0.570 |
| FactConsolidation (all 8) | 800 | 0.651 | 0.650 | 0.651 | single-hop 0.982, multi-hop 0.320 |
| ICL (5 datasets) | 500 | 0.928 | 0.926 | 0.926 | 0.890–0.950 per dataset |
| detective_qa | 71 | 0.817 | 0.817 | 0.817 | LRU multiple-choice |
| recsys_redial | 200 | — | — | — | recall@1 0.061 / @5 0.121 / @10 0.179 |
| infbench_sum | 100 | — | — | — | simplified judge: recall 0.403 / precision 0.414 / F1 0.390 |

Coverage is **3,671 / 3,671 QAs (100%)**: all direct cells, 300
`longmemeval_s*` questions mapped from the full LongMemEval run, and 100
infbench_sum summaries. Caveats: recsys uses approximate normalized title
matching, infbench_sum samples 30 chunks/book and uses a simplified combined
judge rather than the official three-judge pipeline, and all scores are local
rather than an official leaderboard submission. Multi-hop retrieval remains the
main bottleneck in FactConsolidation and RULER-QA2.

## Reproducibility and data hashes

Public datasets and generated reports stay in ignored directories and are not
distributed; fetch them from their public releases and verify:

```text
79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4  locomo10.json
d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442  longmemeval_s_cleaned.json
56c3cd80fb6731a3e53cd1a6be3148f54df60ff2d290ee50e28f8acebf9655c1  Accurate_Retrieval-00000-of-00001.parquet
24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45  Conflict_Resolution-00000-of-00001.parquet
5ab175461954db67770d4a4cb69e569b513ebb96aceb9ee79b57f67488bcd539  Long_Range_Understanding-00000-of-00001.parquet
5338753be48f925d03318eed66117286e3489025fabe050a547bd086cd7d79c0  Test_Time_Learning-00000-of-00001.parquet
```

- `longmemeval_s_cleaned.json` is the public cleaned LongMemEval-S release
  (`xiaowu0162/longmemeval-cleaned`).
- `locomo10.json` is the public LoCoMo release.
- The four parquet files are the public `ai-hyz/MemoryAgentBench` release
  (`data/` directory).

Commands to reproduce the headline retrieval runs are shown in the benchmark
sections above and in [`status-memory.md`](status-memory.md). Private old-fact
and old-user-question suites are generated locally from a private memory store;
only aggregate metrics should be published.

## Limitations

- The default hash embedder is a lexical/subword baseline, not a trained
  semantic encoder; paraphrase-only queries can miss. BGE-small is available on
  CPU (`--embedder bge`) and improves the LoCoMo retrieval numbers above, but
  multi-hop questions remain a significant gap.
- Extractive answers are evidence quotes, not fluent synthesis. Use the
  OpenAI-compatible reader or let an agent read the evidence for natural
  answers.
- The old-fact suite is a retrieval/identifier benchmark on a private sample,
  and the LoCoMo retrieval numbers above measure evidence recall rather than QA;
  the strong-reader LLM-judge scores use the same subscription model family for
  reader and judge (a separate `gpt-6.2-sol` judge gave 84.4% LME / 71.7%
  LoCoMo) and are not independent third-party leaderboard scores.
  MemoryAgentBench covers all 3,671 / 3,671 QAs (all extraction/retrieval and
  ICL cells complete, LongMemEval_s* mapped, recsys with approximate
  title-match scoring, infbench_sum with sampled chunks and a simplified
  combined judge); external third-party replication remains open.
- LongMemEval multi-session aggregation (76.7%) and single-session preference
  (73.3%) remain its weakest QA categories, though user-turn digest evidence
  raised both substantially; LoCoMo multi-hop and open-domain answers remain
  weak even with the wider evidence pack.
- Tool outputs and reasoning traces are excluded by default because they
  dominate raw log size. They can be stored with `--include-tools`; they are
  not part of the default token tape or embedding index.
- Deduplication merges identical texts within a session; occurrence counts are
  not preserved separately beyond the surviving message row.
- Raw archives are private. The store is not encrypted at rest by this layer;
  use an encrypted volume and keep `memory_results/` out of git.
