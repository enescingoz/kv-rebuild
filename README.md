# KV Rebuild

**Lossless, verifiable long-term memory for agents — plus local KV-cache research on Apple Silicon.**

Store every conversation turn or document chunk losslessly, retrieve with hybrid search, reopen every citation byte-exact, and return an explicit refusal when the evidence is missing. The same repository contains KV Rebuild's full-attention and local-cache experiments for Qwen2.5-1.5B.

[Quick start](#quick-start) · [Features](#what-you-get) · [Benchmarks](#benchmarks) · [Reproducibility](#reproducibility-and-privacy) · [MCP](#mcp-for-agents) · [KV research](#kv-rebuild-research) · [Docs](docs/)

## Headline results

| Evaluation | Result |
|---|---|
| **LongMemEval-S**, full 500 questions | **85.6%** LLM-judge correct (428/500; **84.4%** with a separate judge model), refusal 14.4%, token F1 0.514 |
| **LoCoMo**, full 1,986 questions | **71.8%** LLM-judge correct (1,107/1,542; **71.7%** separate judge), **93.3%** adversarial refusal, token F1 0.428 |
| **MemoryAgentBench**, all **3,671 / 3,671** QAs | direct extraction/QA substring EM **0.857**; EventQA 0.959; ICL 0.928; Conflict Resolution 0.651 (single-hop 0.982, multi-hop 0.320); RULER-QA 0.760; recsys recall@10 0.179; infbench_sum simplified-judge F1 0.390 |
| **Private-history local proof** (28,675 messages, 8.22M tokens) | lossless tape **3.04 MB**, 18.05 MB text blobs, ~209 MB SQLite DB with FTS + vectors; old-fact accuracy 0.92, recall@8 0.96, verify passes |

**Scope note.** The strong-reader QA runs use the user's **Codex CLI / ChatGPT subscription on public benchmark data only** — never private history. The separate judge model confirms the main scores, but both reader and judges share the same subscription; this is not an independent third-party leaderboard submission. Recsys and infbench_sum scores are explicitly approximate (title-match scoring and a simplified combined judge respectively).

## What you get

- **Lossless, auditable storage** — content-addressed compressed text blobs (SHA-256) plus a lossless Qwen token tape with per-page CRC32; `verify` checks every blob and tape span, and `open <id>` reopens the exact original text.
- **Hybrid retrieval** — BM25 + trigram substring search + dense cosine (deterministic hash or BGE-small ONNX CPU / MLX), reciprocal-rank fusion, query coverage/code bonuses, project/session/role/time filters and `--as-of` time travel.
- **Evidence-first answering** — grouped ±4-turn windows, hybrid session/user-turn digests for multi-session questions, strict citation validation, and a support/coverage refusal gate. Readers: local extractive default, optional OpenAI-compatible endpoint, experimental span reader, and a batched public-data Codex strong-reader harness.
- **Agent interface** — newline-delimited JSON-RPC MCP stdio server with five tools; CLI for ingest, index, search, ask, open, eval, stats, verify and MCP.
- **Importers** — development-log exports, ChatGPT `conversations.json`, generic JSONL, and plaintext/markdown/code/CSV/JSON files as overlapping chunks.
- **Evaluation harnesses** — reproducible public benchmarks for LoCoMo, LongMemEval-S and MemoryAgentBench, plus private local old-fact/old-user-question suite builders. 29 unit tests pass.
- **Local KV-cache research** — full-attention verification through 1,310,720 tokens and lossless local-attention experiments through 4M tokens (see [KV research](#kv-rebuild-research)).

## Quick start

```bash
# Install core dependencies in an isolated environment
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r memory/requirements.txt

# Optional: CPU BGE-small semantic embeddings (recommended for large histories)
uv pip install --python .venv/bin/python -r memory/requirements-onnx.txt

# Ingest any supported history (examples)
.venv/bin/python -m memory --db memory_results/memory.sqlite3 \
  ingest files ./notes ./docs --project handbook
.venv/bin/python -m memory --db memory_results/memory.sqlite3 \
  ingest jsonl chats.jsonl
.venv/bin/python -m memory --db memory_results/memory.sqlite3 \
  ingest chatgpt --source conversations.json
.venv/bin/python -m memory --db memory_results/memory.sqlite3 \
  ingest devlogs --source /path/to/devlog-export

# Build vectors (hash default; add --embedder bge-onnx --model-path DIR for BGE)
.venv/bin/python -m memory --db memory_results/memory.sqlite3 index

# Verify integrity, search, answer with citations, reopen exact evidence
.venv/bin/python -m memory --db memory_results/memory.sqlite3 verify --decode-tape
.venv/bin/python -m memory --db memory_results/memory.sqlite3 search "deployment rollback" --top-k 5
.venv/bin/python -m memory --db memory_results/memory.sqlite3 ask "What did we decide about rollback?"
.venv/bin/python -m memory --db memory_results/memory.sqlite3 open 42

# MCP server for agent clients
.venv/bin/python -m memory --db memory_results/memory.sqlite3 mcp

# Tests
.venv/bin/python -m unittest discover -s memory/tests -v
```

Keep real histories, databases, exports and generated suites out of git: `memory_results/` and common database/JSONL extensions are already ignored. See [docs/memory_system.md](docs/memory_system.md) for schema, refusal gate details, BGE options and all commands.

## Benchmarks

| Benchmark | Coverage | Key results |
|---|---|---|
| [LongMemEval-S](docs/memory_system.md#strong-reader-evaluation-through-codex-cli-public-benchmarks-only) | full 500 | 85.6% judge correct; multi-session 76.7%, preference 73.3%, temporal 83.5%, knowledge-update 94.9%, single-user 92.9%, assistant 96.4% |
| [LoCoMo](docs/memory_system.md#strong-reader-evaluation-through-codex-cli-public-benchmarks-only) | full 1,986 | 71.8% judge correct; multi-hop 37.9%, temporal 71.3%, open-domain 42.7%, single-hop 86.6%; adversarial refusal 93.3% |
| [MemoryAgentBench](docs/memory_system.md#public-benchmark-memoryagentbench-all-3671-qas-covered) | all 3,671 | EventQA 0.959, RULER-QA 0.760, FactConsolidation 0.651, ICL 0.928, detective QA 0.817, recsys recall@10 0.179, infbench_sum simplified F1 0.390 |
| Private local history | 28,675 msgs / 8.22M tokens | lossless tape 3.04 MB; old-fact answer 0.92, recall@8 0.96, false refusal 0; old-user-question answer 0.88, context recall 1.00 |

Full methodology, limitations, dataset hashes, commands and reports are in [docs/status-memory.md](docs/status-memory.md) and [docs/memory_system.md](docs/memory_system.md). Public benchmark data and generated reports stay local in ignored directories.

## Reproducibility and privacy

- **Public data only** is sent to the optional Codex reader/judge; private histories are never sent externally and never committed.
- **Pinned public datasets** and SHA-256 hashes are listed in [docs/memory_system.md](docs/memory_system.md#reproducibility-and-data-hashes).
- **Deterministic local checks** include evidence recall, token F1, exact/substring match, integrity verification and 29 unit tests.
- **Known limitations:** default local extractive answers are conservative; multi-hop/preferences/open-domain synthesis and recommendation remain the weakest areas; the store is not encrypted at rest; external independent replication is still pending.

## MCP for agents

`python -m memory --db ... mcp` exposes five tools over stdio JSON-RPC 2.0:

- `memory_search` — hybrid search with project/session/role/time filters and neighbour windows
- `memory_ask` — answer with verified citations or explicit refusal
- `memory_open` — exact SHA-256-verified message text by id
- `memory_stats` — counts, storage, embedding coverage and integrity summary
- `memory_projects` — project list with counts and date ranges

<a id="what-have-we-verified"></a>
<a id="stock-qwen-vs-kv-rebuild"></a>

## KV Rebuild research

The repository also contains **KV Rebuild**, testing on-demand KV cache reconstruction and full attention with Qwen2.5-1.5B on Apple Silicon:

- **Full attention through 1,310,720 tokens**: measured **2.25 GB peak** process memory vs an estimated 40.67 GB fully in RAM; **28.20 GB** packed KV; **28/28** layers, **12/12** greedy predictions and **262,144/262,144** new hidden rows matched a two-head reference.
- **Local attention through 4M tokens**: all **4,194,304** Python token IDs recovered losslessly; **3.44 GB** measured peak; archive + active KV 5.57 MB for the synthetic Python archive; bit-exact local replay, direct seek and quote recovery experiments.
- Full code, measurements and caveats: [docs/full_reference.md](docs/full_reference.md), [docs/method.md](docs/method.md), [docs/benchmarks.md](docs/benchmarks.md).

## License and citation

- [BSD with attribution](LICENSE) — if you redistribute the software, retain the acknowledgment in clause 4 and follow the license terms.
- Please cite [KV Rebuild](CITATION.cff).
