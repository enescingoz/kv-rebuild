# Goal 1 status — verifiable long-term memory

**Milestone status: Goal 1 v7.** Lossless verifiable memory layer with
BGE-ONNX semantic index on the real history, hybrid retrieval with ±4-turn
evidence windows, exact citation reopening, calibrated refusal gating, CLI and
MCP agent interface. Full public evidence-retrieval evaluations completed
(LoCoMo 1,986 questions; LongMemEval-S 500 questions). Strong-reader + LLM-judge
QA completed on both full public benchmarks using public benchmark data only:
full LongMemEval-S **85.6%** judged correct (428/500) and full LoCoMo **66.6%**
judged correct (1,027/1,542 judged with reference), with **93.3%** refusal on
LoCoMo's 446 adversarial questions. Added a MemoryAgentBench retrieval/QA
harness and evaluated full FactConsolidation (800 questions), EventQA (1,500),
RULER-QA (200), in-context-learning tasks (500), recsys_redial (200), and
detective QA (71), plus the 300 LongMemEval_s* questions mapped from the full
LongMemEval run: direct 3,071-question mixed slice scored **85.7% substring
exact match** (mean F1 0.857), and recsys recommendation reached recall@1
0.061 / recall@5 0.121 / recall@10 0.179. MemoryAgentBench coverage is now
**3,571 / 3,671 QAs**; the only unrun subset is `infbench_sum` (100 free-form
summarization items), which needs a map-reduce/judge pipeline. Open items:
`infbench_sum`, independent third-party replication, and leaderboard submission
with a separate judge model (the current strong reader and judge share the
Codex subscription).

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
  - `benchmarks/codex_eval.py` — batched strong-reader + LLM-judge harness through a logged-in Codex CLI, restricted to public datasets only. Supports `question_date`-aware temporal reasoning, hybrid session-diverse evidence packs with per-session user-turn digests, resumable/shardable answer and judge runs, partial-judgment reporting, and JSONL records containing Unicode line separators.
  - `benchmarks/memoryagentbench.py` — public MemoryAgentBench ingestion (facts/examples/context chunks), retrieval evidence preparation, batched Codex reader and deterministic substring/EM/F1 scoring; optional `pyarrow` dependency in `requirements-mabench.txt`.
  - `__main__.py` — CLI (`ingest`, `index`, `stats`, `verify`, `search`, `ask`, `open`, `eval`, `projects`, `mcp`).
- 28 unit tests pass (`unittest discover -s memory/tests`), including lossless tape round-trip/tamper detection, exact reopen, hybrid filters, as-of updates, missing-entity refusal, MCP protocol, OpenAI mock reader, judge mock, ChatGPT importer, file importer, public-benchmark helpers, Codex-eval parser/prompt/Unicode JSONL helpers, MemoryAgentBench chunk/split/scoring/ingest/recsys helpers, BGE optional embedder, and synthetic development-log fixture ingestion.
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
- **LongMemEval-S strong-reader QA (full 500 questions; Codex CLI subscription reader + batched LLM judge; public data only)**: **85.6% (428/500) judged correct**, refusal rate 14.4%, valid citation 85.6%, mean token F1 0.514. By category LLM-judge accuracy: knowledge-update 94.9%, single-session-assistant 96.4%, single-session-user 92.9%, single-session-preference 73.3%, multi-session 76.7%, temporal-reasoning 83.5%. Evidence assembly drove the gain: flat top-12 ±2 12k-char pack 63.6% → first hybrid extra-session snips 71.2% → current pack **85.6%**. The current pack keeps a 10k-char base pack and appends all short user turns (capped 1.2k chars/session) for up to 14 candidate sessions, 22k total, plus `question_date`; user turns are only ~1.3k chars/session on average versus ~9k for verbose assistant turns, so this captures personal facts/preferences across sessions. Expected-session coverage is 0.957. On the 100-question tuning subset the sequence was 65.0% → 76.0% → 90.0%. Reader and judge use the same Codex subscription, so this is a strong-reader milestone, not an independent leaderboard score.
- **LoCoMo strong-reader QA (full 1,986 questions; Codex CLI reader on compact evidence packs top-6 ±2 / 3.2k chars, full batched LLM judge)**: **66.6% (1,027/1,542) LLM-judge correct** on judged answerable questions; mean token F1 **0.403**, exact 4.7%, reference-containing 28.2%, refusal on answerable 15.4%, valid citation 65.7%. **Adversarial refusal on the 446 unanswerable questions: 93.3%** (extractive gate was 18.0%). Per-category LLM-judge accuracy / token F1: multi-hop 29.8% / 0.323, temporal 68.2% / 0.575, open-domain 34.4% / 0.189, single-hop 81.9% / 0.602. Wider 8k-char evidence packs improve offline evidence coverage (e.g. multi-hop mean evidence recall 0.369 → 0.507 on a 300-question probe) but the full strong-reader run above used the compact pack.
- **MemoryAgentBench (public; Codex strong reader; 3,271 direct questions + 300 LongMemEval_s* questions mapped from the full LongMemEval run)**: direct extraction/QA slice substring exact match **0.857**, exact match 0.849, mean F1 0.857 (3,071 questions). By competency:
  - Accurate Retrieval: EventQA full 1,500 (substring **0.959**: `eventqa_full` 0.934, `eventqa_65536` 0.982, `eventqa_131072` 0.960); RULER-QA full 200 (substring 0.760: `ruler_qa1_197K` 0.950, `ruler_qa2_421K` 0.570); LongMemEval_s* 300 mapped from the full LongMemEval run (substring 0.477, LLM-judge 0.723). Ranking more top context chunks instead of adjacent-chunk neighbours improved RULER-QA substring EM from 0.610 to 0.760 and detective QA from 0.620 to 0.817; a 6-chunk / 4k-char context budget was used for EventQA.
  - Conflict Resolution: FactConsolidation full 800 (substring **0.651**; single-hop 0.982 average across 4 context sizes, multi-hop 0.320; single-hop range 0.970–1.000, multi-hop 0.070–0.690).
  - Test-Time Learning: ICL full 500 (banking77 0.950, clinic150 0.950, nlu 0.890, trec_coarse 0.940, trec_fine 0.910); `recsys_redial` full 200 recommendation recall@1 **0.061**, recall@5 **0.121**, recall@10 **0.179** (normalized exact movie-title matching against `entity2id.json`; official script uses nearest-edit-distance matching, so not directly comparable).
  - Long-Range Understanding: `detective_qa` full 71 (substring **0.817**).
  - Coverage is **3,571 / 3,671 QAs** (97.3%): all of AR/CR/TTL plus detective QA and mapped LongMemEval_s*; only `infbench_sum` (100 free-form book summaries, requiring a map-reduce/summarization judge) remains. These are local retrieval+reader results with deterministic MemoryAgentBench scoring, not an official leaderboard submission.
- **LongMemEval-S, full 500 questions** (retrieval only; 23,867 sessions; 246,738 messages; hash embeddings + BM25/trigram, message_k=50): answer-session recall@10 any **0.980**, all **0.900**; recall@5 any 0.952, all 0.828; median retrieval ~0.33 s. This is evidence-session retrieval, separate from QA accuracy above.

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

- Default reader is extractive; synthesis quality is intentionally conservative. An OpenAI-compatible reader is implemented and mock-tested; full QA above uses the external Codex strong reader on public datasets.
- The private large history is now indexed with quantized BGE-small ONNX (CPU, 128-token truncation, ~20.5 min for 28k messages). The hash index remains the fast (69 s) fallback. BGE ONNX left old-fact accuracy slightly below the hash baseline (0.92 vs 1.00) while raising old-user-question direct recall (0.40 → 0.48); the two indexes are complementary, and 128-token truncation loses later parts of long turns.
- Tool calls/outputs are stored only with `--include-tools`; they are not embedded and not in the default token tape.
- Duplicate texts are deduplicated per session by `(role, text hash)`.
- Empty exported session shells are recorded as sessions without messages.
- Raw encrypted reasoning blocks, token telemetry, and compacted summaries are intentionally not stored.
- The strong-reader QA runs use the user's Codex subscription on public LoCoMo / LongMemEval-S data only; no private history is sent externally. Reader and judge share the same subscription model family, so independent judge/leaderboard submission is still pending.
- Adversarial refusal is now strong with the strong reader (LoCoMo unanswerable refusal 93.3%) but conservative: 15.4% of answerable LoCoMo questions are refused, and the deterministic/extractive gate alone remains ~18% on adversarial questions.
- LongMemEval strong-reader errors remain lowest on single-session preference (73.3%) and multi-session aggregation (76.7%); LoCoMo multi-hop (29.8% judge, 0.323 F1) and open-domain (34.4%) are weakest. Temporal reasoning rose to 83.5% on LongMemEval after adding `question_date` and user-turn digests.
- Single-session-preference (0.867 any recall@10) and multi-session (0.827 all recall@10) remain the weakest LongMemEval-S categories.
- MemoryAgentBench coverage is 3,571 / 3,671 QAs: EventQA (1,500), FactConsolidation (800), RULER-QA (200), ICL (500), recsys_redial (200) and detective QA (71) are complete; LongMemEval_s* (300) is mapped from the full LongMemEval run. Status: only `infbench_sum` (100 free-form summarization items) is unrun and needs a map-reduce/summarization judge pipeline. Multi-hop retrieval remains the main retrieval weakness (FactConsolidation multi-hop 0.320 vs single-hop 0.982; RULER-QA2 0.570 vs QA1 0.950), and recsys recall@10 is 0.179.
- LoCoMo strong-reader results use the compact evidence pack; an 8k-char evidence probe improved offline coverage (multi-hop mean evidence recall 0.369 → 0.507) but the full reader run has not been repeated with wider evidence.
- No external users or independent third-party replication yet. The public harnesses, pinned dataset hashes/commands, tests and synthetic/private-suite builders are available for an independent rerun.

## Coordination

- Branch `goal/memory` is pushed to origin and not merged into `dev`. Goal 2 files were not edited. `memory_results/` and local databases are git-ignored private artifacts.
- GPU-heavy work is avoided while Goal 2's 4M build runs.
