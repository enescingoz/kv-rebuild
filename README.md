# KV Rebuild

**Reliable, verifiable long-term memory — plus local KV-cache research on Apple Silicon.**

A local-first memory layer that stores every conversation turn or document chunk losslessly, retrieves with hybrid search, reopens every citation byte-exact, and refuses when evidence is missing. The same repository contains KV Rebuild's Qwen2.5-1.5B long-context and local-cache experiments.

[Memory docs](docs/memory_system.md) · [Memory results](docs/status-memory.md) · [All benchmarks](docs/benchmarks.md) · [Quick start](#quick-start) · [Reproduce](docs/memory_system.md#reproducibility-and-data-hashes) · [Cite](CITATION.cff)

## What have we verified?

| Capability | Evidence | Status | Proof |
|---|---|---|---|
| Reliable general memory (memory layer) | Full public QA with a strong external reader: LongMemEval-S **85.6%** judge correct (84.4% separate judge), LoCoMo **71.8%** (71.7% separate judge) with **93.3%** adversarial refusal; MemoryAgentBench **3,671/3,671** QAs covered (direct extraction/QA 85.7% substring EM) | 🟢 Demonstrated | [Memory status](docs/status-memory.md) · [Benchmark details](docs/memory_system.md#strong-reader-evaluation-through-codex-cli-public-benchmarks-only) |
| Lossless verifiable memory store | 28,675 real-history messages / 8.22M tokens: 3.04 MB token tape with CRC32, 18.05 MB SHA-256 text blobs, exact citation reopening, `verify --decode-tape` passes; 29 unit tests | 🟢 Verified | [Memory layer](docs/memory_system.md) · [Tests](memory/tests/) · [Status](docs/status-memory.md) |
| Hybrid retrieval & evidence assembly | BM25 + trigram + dense (hash or BGE-small ONNX), ±4-turn windows and session/user-turn digests; LoCoMo context recall 0.944 any / 0.862 all; RULER-QA 0.760; EventQA 0.959; ICL 0.928 | 🟢 Demonstrated | [Retrieval](docs/memory_system.md#retrieval) · [Benchmarks](docs/benchmarks.md#reliable-long-term-memory-goal-1) |
| Citations, refusal & agent interface | Every citation reopens SHA-256-verified text; LoCoMo answerable false refusal 10.5%, adversarial refusal 93.3%; CLI + 5-tool MCP stdio + devlog/ChatGPT/file/JSONL importers | 🟢 Demonstrated | [Readers & refusal](docs/memory_system.md#readers-and-refusal) · [MCP](docs/memory_system.md#mcp-tools) · [Importers](docs/memory_system.md#development-log-importer-details) |
| Lossless token storage (KV archive) | All **4,194,304** Python token IDs recovered in order | 🟢 Verified | [Storage & validation](docs/method.md#storage-and-validation) · [4M run](runs/continuous.json) |
| Semantic retrieval (KV archive) | **61/64** reworded assignments located in 4M tokens | 🟢 Demonstrated | [Semantic rewind](docs/semantic_rewind.md) |
| Bit-exact local KV reconstruction | **71/71** sampled blocks matched the continuous local run bit for bit | 🟢 Verified | [Local KV run](docs/method.md#full-run-on-python-source) |
| Skip full-history inference at a known offset | At most **1,920** input positions replayed; **192/192** predictions matched at six checkpoints | 🟢 Verified | [Direct seek](docs/direct_seek.md#check-against-a-continuous-run-from-token-zero) |
| Integrated search and inference (A+B) | **38/39** evidence hits on single-session questions; 4.12 GB peak, 1.51 s median through four predictions | 🟢 Demonstrated | [Public QA](docs/public_qa.md#live-search-rewind-and-inference) |
| Local KV-archive memory reader | **461/470** evidence sets in the top ten within each history; top-five readers gave 110/470 exact matches with Qwen2.5-1.5B / 141/470 with Qwen3-4B; citations with retries reached 148/470 but refused only 5/30 unanswerable questions | 🟡 Open | [Time memory](docs/time_memory.md#did-the-reader-use-later-messages) |
| Full-attention equivalence | Through **1,310,720** positions: **28/28** layers, **56/56** K/V digests, **262,144/262,144** new hidden rows and **12/12** predictions matched; **2.25 GB** reader peak vs 40.67 GB fully in RAM. At 4M, layer 1 of 28 with both KV heads peaked at 4.76 GB; whole-model predictions remain untested | 🟢 Verified to 1.31M · 🔴 4M open | [Full reference](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) · [Attention status](docs/status-attention.md) · [4M first layer](docs/first_layer.md) |

## Reliable long-term memory

The memory layer is standalone and local-first: SQLite + content-addressed blobs + lossless token tape, hybrid BM25/trigram/dense retrieval, exact citations, explicit refusal, CLI and MCP. Optional BGE-small ONNX/MLX embeddings; no required cloud service.

- **Public results** use the user's Codex CLI / ChatGPT subscription on public benchmark data only; private history is never sent externally. A separate judge model (`gpt-6.2-sol`) confirmed LongMemEval **84.4%** and LoCoMo **71.7%**. Recsys and `infbench_sum` scores are explicitly approximate; independent third-party replication is pending.
- **Weakest areas:** multi-hop synthesis, preferences, open-domain LoCoMo, recommendation, and full-book summarization. The default local extractive reader is conservative; strong-reader results use the optional external reader.
- **Privacy:** real exports/databases/reports live in ignored `memory_results/`; never commit them. Public dataset hashes and full commands are in [docs/memory_system.md](docs/memory_system.md).

### Quick start

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r memory/requirements.txt
# optional CPU BGE-small embeddings:
uv pip install --python .venv/bin/python -r memory/requirements-onnx.txt

.venv/bin/python -m memory --db memory_results/memory.sqlite3 \
  ingest files ./notes ./docs --project handbook
.venv/bin/python -m memory --db memory_results/memory.sqlite3 index
.venv/bin/python -m memory --db memory_results/memory.sqlite3 verify --decode-tape
.venv/bin/python -m memory --db memory_results/memory.sqlite3 ask "What did we decide about rollback?"
.venv/bin/python -m memory --db memory_results/memory.sqlite3 mcp
.venv/bin/python -m unittest discover -s memory/tests -v
```

More: [memory_system.md](docs/memory_system.md) · [status-memory.md](docs/status-memory.md) · [benchmarks.md](docs/benchmarks.md).

## KV Rebuild research

- **Full attention through 1,310,720 tokens:** 28.20 GB packed KV on disk, **2.25 GB** measured reader peak vs **40.67 GB** fully in RAM; verified against a two-head reference at the 1M anchor. Predictions beyond Qwen's 131K configured window are extrapolated and repetitive; matches establish numerical agreement only.
- **Local attention through 4M tokens:** lossless 2.93 MB token archive + 2.64 MB active KV for the synthetic Python run, 3.44 GB measured peak, all 4,194,304 token IDs recovered; bit-exact replay, direct seek and quote recovery tested separately.
- Full measurements and caveats: [docs/full_reference.md](docs/full_reference.md) · [docs/method.md](docs/method.md) · [docs/benchmarks.md](docs/benchmarks.md) · [docs/status-attention.md](docs/status-attention.md).

```bash
CHECK_MODEL=1 python -m unittest discover -s experiments -v
```

## License and citation

- [BSD with attribution](LICENSE) — retain the acknowledgment in clause 4 when redistributing.
- Please cite [KV Rebuild](CITATION.cff).
