# Search conversations and notes locally

Import a chat export or a folder of notes, search it, then reopen the exact text behind a citation. The [memory package](../memory/) runs independently of the Qwen attention experiments.

[Try it](#quick-start) · [Import your history](#import-your-history) · [Use MCP](#mcp-tools) · [Benchmark results](status-memory.md)

## Quick start

Run from the repository root with Python 3.12 and [uv](https://docs.astral.sh/uv/). This example uses a new local SQLite database and a sample note. It needs no weights or API key.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r memory/requirements.txt

mkdir -p memory_results
db=memory_results/demo.sqlite3
printf '%s\n' 'The dashboard color code is 640645.' > memory_results/demo.md
python -m memory --db "$db" ingest files memory_results/demo.md
python -m memory --db "$db" index
python -m memory --db "$db" ask "What is the dashboard color code?" --reader extractive
python -m memory --db "$db" open 1
python -m memory --db "$db" verify
```

You should see **640645** and citation **M:1**. `open 1` checks the original text against its SHA-256 and prints it. `verify` should return `"ok": true`. With your own data, replace `1` with the ID from your search.

## Import your history

Use a separate database for real data. Pick one importer and replace its example path.

```bash
db=memory_results/history.sqlite3
python -m memory --db "$db" ingest chatgpt --source /path/to/conversations.json
```

| Other input | Replace the part after `ingest` with |
|---|---|
| Notes or source files | `files /path/to/notes --project notes` |
| JSONL messages | `jsonl /path/to/chat.jsonl` with `text`, `role`, `ts` and `session_id` |
| Development logs | `devlogs --source /path/to/export`. Use `--no-tape` without a tokenizer |

- **Stored text** · [Importers](../memory/ingest.py) select messages or overlapping document chunks. Reimporting a session replaces its rows. Development logs merge duplicate messages by role and text, and omit tools unless you pass `--include-tools`.
- **Token IDs** · For a lossless token archive, add `--build-tape` to `files`, `chatgpt` or `jsonl`. Development logs build it by default. Supply `--tokenizer PATH` or use `~/models/Qwen2.5-1.5B/tokenizer.json`. Check it with `verify --decode-tape`.
- **Privacy** · The database contains recoverable text and has no built-in encryption. Keep it, exports and generated evaluations outside Git. Use `--reader extractive` for local quotes. The default `auto` sends evidence to an external reader if both its API key and model are configured.

## Search, ask and verify

```bash
python -m memory --db "$db" index
python -m memory --db "$db" search "color code" --top-k 5 --neighbors 2
python -m memory --db "$db" ask "What color code did we choose?" --reader extractive
python -m memory --db "$db" verify
```

[Search](../memory/retrieve.py) combines word matches, substring matches and vector similarity. Filter with `--project`, `--session-id`, `--role`, `--as-of`, `--since` or `--until`. A citation verifies the stored passage. The reader can still choose an irrelevant passage or miss an answer. Use `ask ... --json` to see the score and refusal decision.

<details>
<summary>Optional semantic search and answer models</summary>

The default hash index works best for shared vocabulary. For paraphrases, rebuild with BGE-small using one of these backends.

| Backend | Install with `uv pip install -r` | Index options |
|---|---|---|
| CPU ONNX | [memory/requirements-onnx.txt](../memory/requirements-onnx.txt) | `--embedder bge-onnx --model-path DIR --batch-size 128` |
| MLX | [memory/requirements-bge.txt](../memory/requirements-bge.txt) | `--embedder bge --model-path DIR --batch-size 32` |

Use a directory with `tokenizer.json` and `model.onnx`, `model_quantized.onnx` or `model.safetensors` for your backend. The ONNX default reads the first 128 tokens of each message. Both BGE backends run on CPU.

- `--reader span` uses [MiniLM](../memory/span_reader.py) locally. Install the MLX dependencies above. Point `MEMORY_SPAN_MODEL` at a `deepset/minilm-uncased-squad2` directory containing `config.json`, `model.safetensors` and `vocab.txt`.
- `--reader openai` sends the question and supporting passages to a compatible endpoint. Configure `MEMORY_READER_BASE_URL`, `MEMORY_READER_MODEL` and `MEMORY_READER_API_KEY`. The reader can refuse if evidence is weak or citations are missing.

</details>

## MCP tools

Start the [stdio server](../memory/mcp_server.py) from the repository root with `python -m memory --db "$db" mcp`. For a client, use absolute paths to the environment’s Python executable and the database, and set the working directory to the repository root.

- `memory_search` and `memory_ask` return evidence or a cited answer.
- `memory_open` reopens an original message by ID.
- `memory_projects` and `memory_stats` describe the store.

## Benchmark snapshot

| Private development history | Recorded result |
|---|---:|
| Imported dialogue | 28,675 messages · 8,221,776 tokens |
| Token archive | 3,043,801 bytes |
| Compressed source text | 18.05 MB |
| Database including indexes | ~176–185 MB with hashing, ~209 MB with BGE |
| Integrity check | All stored blobs and token spans passed |

The [private tests](status-memory.md#private-memory-checks) report aggregates only. To check the package on synthetic data, run `python -m unittest discover -s memory/tests -v`.

## Strong-reader evaluation through Codex CLI (public benchmarks only)

A separate judge scored **84.4% on LongMemEval-S** and **71.7% on LoCoMo**. These runs used an external reader and judge from the same subscription. The local example above returns quotes. [See the datasets, commands and scoring limits](status-memory.md#reproduce-the-public-evaluations).
