# Goal 1 status — verifiable long-term memory

**Milestone status: Goal 1 v2.** Lossless verifiable memory layer with
BGE-ONNX semantic index on the real history, hybrid retrieval with ±4-turn
evidence windows, exact citation reopening, refusal gating, CLI and MCP agent
interface. Full public evidence-retrieval evaluations completed: LoCoMo (all
1,986 questions) and LongMemEval-S (all 500 questions). Multi-hop retrieval
improved; open items are an official strong-reader/LLM-judge answer score,
adversarial refusal verification, MemoryAgentBench and independent external
replication (details below).

Branch: `goal/memory`, based on `dev` at `1d8f3d6` (separate worktree).
Owner: memory track. Goal 2 files/branches were not touched.

## Current state (2026-12-25)

### Delivered

- `memory/` package: standalone lossless memory layer with no MLX dependency at its core.
  - `tape.py` — lossless Qwen token tape with BZip2/base-V packing and per-page CRC32.
  - `store.py` — SQLite metadata + content-addressed compressed text blobs + token tape + FTS5/trigram + embeddings.
  - `ingest.py` — read-only development-log export importer, ChatGPT export importer, files/markdown chunk importer and generic JSONL importer.
  - `embed.py`, `index.py` — deterministic 384-d hashing embeddings, optional BGE-small MLX embeddings and optional quantized ONNX BGE-small (CPU, multi-threaded).
  - `retrieve.py` — hybrid BM25 + trigram + dense retrieval, project/session/role/time/as-of filters, cached dense matrix, grouped evidence windows (hit plus ordered ±4 neighbours).
  - `answer.py` — extractive reader, optional local span reader and OpenAI-compatible reader, strict citations, missing-specific-term and dense/coverage refusal gate.
  - `mcp_server.py` — minimal MCP stdio server with five tools.
  - `eval.py`, `old_facts.py` — benchmark harness and old-fact / old-user-question suite builders.
  - `benchmarks/locomo.py`, `benchmarks/longmemeval.py` — public evidence-retrieval evaluation harnesses.
  - `span_reader.py` — optional local MiniLM extractive span reader (experimental).
  - `judge.py` — optional OpenAI-compatible LLM-judge adapter for answer grading (mock-tested).
  - `__main__.py` — CLI (`ingest`, `index`, `stats`, `verify`, `search`, `ask`, `open`, `eval`, `projects`, `mcp`).
- 20 unit tests pass (`unittest discover -s memory/tests`), including lossless tape round-trip/tamper detection, exact reopen, hybrid filters, as-of updates, missing-entity refusal, MCP protocol, OpenAI mock reader, judge mock, ChatGPT importer, file importer, public-benchmark helpers, BGE optional embedder, and synthetic development-log fixture ingestion.
- Real local ingestion completed on one private development-log sample (read-only source; no content is committed).

### Benchmark snapshot

Source: one private ~3-month local development-log sample, dialogue only (28,675 messages; 8.2M tokens). No logs, projects, paths or dates are published.

| Metric | Value |
|---|---:|
| Messages stored | 28,675 (user + assistant) |
| Unique text / compressed blobs | 40.2M chars / 18.05 MB zlib blobs |
| Lossless token tape | 8,221,776 tokens → **3,043,801 bytes** (0.370 B/token) |
| Embeddings | 28,675 × 384 (**bge-small-en-v1.5-onnx**, 128-token truncation, 4 CPU threads) |
| SQLite DB with indexes | **~209 MB** (hash-index version was ~176–185 MB) |
| Ingest / index time | ~50 s / ~69 s hash, **~20.5 min BGE-ONNX** |
| Integrity | `verify --decode-tape` passed: all blobs and tape spans verified |

Storage projection at this rate: roughly 1.0 GB/year including FTS + vectors; the token tape alone is ~17 MB/year. Raw development logs for the same period were ~3.82 GiB (~21 GB/year).

### Public benchmark snapshots

- **LoCoMo** (10 conversations, 5,882 turns, 1,986 questions; quantized ONNX BGE-small CPU, 128-token truncation): at top-20, direct any 0.7528 / all 0.6485 / mean 0.6977; including the default ±4-turn context **0.9431 any / 0.8615 all / 0.9036 mean**. Single-hop context 0.9786 any / 0.9762 all; temporal 0.9283 / 0.9097; multi-hop 0.8972 any / **0.4149 all** (up from 0.2695 at ±1 neighbours before the wider evidence window and ONNX embedding switch). Median search ~49 ms.
  - Extractive reader baseline at top-10: only 16.7% of answerable outputs contain the expected string, while 15.7% of answerable questions are refused and 18.0% of the 444 adversarial/unanswerable questions are refused. This separates retrieval (strong) from answer synthesis and adversarial refusal (weak); consumers should use the MCP evidence with their own reasoning reader, and a stronger refusal verifier is still needed. Optional MiniLM span reader margins did not separate adversarial questions on a 199-question probe, so it remains an experimental extractive helper.
- **LongMemEval-S, full 500 questions** (23,867 sessions; 246,738 messages; hash embeddings + BM25/trigram, message_k=50): answer-session recall@10 any **0.980**, all **0.900**; recall@5 any 0.952, all 0.828; median retrieval ~0.33 s. By type all-recall@10: knowledge-update 0.974, single-session-assistant 1.00, single-session-user 1.00, multi-session 0.827, temporal-reasoning 0.842, single-session-preference 0.867. This is evidence-session retrieval, not official QA accuracy.

### Old-fact evaluation (local, not committed)

Generated by `memory.old_facts` from the earliest 30% of the sample: 25 answerable masked-code items plus 4 deliberately unanswerable items. The private suite stays in `memory_results/` (git-ignored).

| Metric (BGE-ONNX index) | Result |
|---|---:|
| Recall@8 | **0.96** (24/25 old codes in top 8; hash baseline 1.00) |
| Answer accuracy (extractive) | **0.92** (23/25; hash baseline 1.00) |
| Correct refusal (unanswerable) | **0.75** (3/4; hash baseline 1.00) |
| False refusal | **0.00** |
| Citation present / citation contains expected evidence | **1.00 / 0.92** |
| Median search / answer latency | ~0.35 s / ~0.36 s |

Scope: this suite checks retrieval and citation reopening of old identifier-like
facts from the oldest 30% of the sample. It is not a general semantic-QA or official
LongMemEval/LoCoMo score.

### Old user-question evaluation (local, not committed)

`memory.old_facts --kind questions` pairs 25 old user requests with the next
assistant reply containing an identifier, plus 4 unanswerable questions. The
question is the user's own wording, so it tests matching natural requests to
their old answers rather than quoting an answer message.

| Metric (BGE-ONNX index) | Result |
|---|---:|
| Direct recall@8 (expected code in the 8 retrieved messages) | 0.48 (hash baseline 0.40) |
| Context recall@8 (including ±2 neighbour turns) | **1.00** |
| Answer accuracy (extractive evidence output) | **0.88** |
| Citation contains expected evidence | **0.92** |
| Correct refusal (unanswerable) | **0.75** (3/4; hash baseline 1.00) |
| False refusal | **0.00** |
| Median search / answer latency | ~0.12 s / ~0.11 s |

Direct recall is low because the matched user message itself ranks first and the
answer is the immediately following assistant reply; grouped ±2 evidence
windows bring the answer-bearing reply into every context and extractive
answers recover 88% of the old codes with a citation. This is why grouped
conversation windows replaced a flat hit-only evidence pack.

## Limitations / open work

- Default reader is extractive; synthesis quality is intentionally conservative. An OpenAI-compatible reader is implemented and mock-tested; real API and official answer-judge evaluation are next.
- The private large history is now indexed with quantized BGE-small ONNX (CPU, 128-token truncation, ~20.5 min for 28k messages). The hash index remains the fast (69 s) fallback. BGE ONNX left old-fact accuracy slightly below the hash baseline (0.92 vs 1.00) while raising old-user-question direct recall (0.40 → 0.48); the two indexes are complementary, and 128-token truncation loses later parts of long turns.
- Tool calls/outputs are stored only with `--include-tools`; they are not embedded and not in the default token tape.
- Duplicate texts are deduplicated per session by `(role, text hash)`.
- Empty exported session shells are recorded as sessions without messages.
- Raw encrypted reasoning blocks, token telemetry, and compacted summaries are intentionally not stored.
- The answer layer is deliberately cautious (extractive by default or an optional OpenAI-compatible reader). Public evidence-retrieval benchmarks are in place: LoCoMo full (1,986 questions, BGE-ONNX) and LongMemEval-S full 500 questions (hash+BM25); an official LLM-judge answer score with a strong reader still requires an external reader/judge endpoint, and MemoryAgentBench has not been run.
- Adversarial refusal is unsolved without a reasoning verifier: retrieval-feature distributions overlap almost completely between answerable and adversarial questions; extractive refusal on LoCoMo's 444 unanswerable questions is ~18%. A strong reader/claim-verifier (or `OPENAI` reader) is needed; the LLM-judge adapter is mock-tested only.
- Multi-hop evidence retrieval improved from 0.27 to 0.415 all-evidence context recall (LoCoMo category 1, top-20 ±4 turns) and single-hop context recall is 0.976 all, but multi-hop remains the hardest category; lower-cased context recall with wider windows still cannot recover evidence whose support depends on images or inference absent from the text.
- Single-session-preference (0.867 any recall@10) and multi-session (0.827 all recall@10) remain the weakest LongMemEval-S categories.
- No external users or independent third-party replication yet. The public harness, pinned dataset hashes/commands, tests and synthetic/private-suite builders are available for an independent rerun.

## Coordination

- Branch is local (`goal/memory`); not merged into `dev`. Goal 2 files were not edited. `memory_results/` and local databases are git-ignored private artifacts.
- GPU-heavy work is avoided while Goal 2's 4M build runs.
