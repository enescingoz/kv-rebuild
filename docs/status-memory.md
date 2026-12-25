# Conversation memory benchmarks

[Run locally](memory_system.md#quick-start) · [Evaluation code](../memory/benchmarks/) · [Repeat the public tests](#reproduce-the-public-evaluations)

**What did we measure?** Retrieval checks whether the right source appeared in the results. Answer grading checks whether a reader used that evidence correctly. Reopening a citation checks the original text.

## Public answers

The reader saw the question and selected passages. The judge saw the question, reference answer and candidate answer. Both ran through Codex CLI. The README quotes a separate judge model from the same subscription, `gpt-6.2-sol`.

| Dataset | Separate judge | First judge | Mean token F1 |
|---|---:|---:|---:|
| LongMemEval-S | **422/500 (84.4%)** | 428/500 (85.6%) | 0.514 |
| LoCoMo | **1,106/1,542 (71.7%)** | 1,107/1,542 (71.8%) | 0.428 |

- **LoCoMo** · We processed 1,986 questions. Only questions with a reference answer entered the judge score. The reader declined 93.3% of adversarial questions. On questions requiring several facts, the first judge scored 37.9%.
- **LongMemEval-S** · Adding short user messages from several sessions and the question date raised the first judge’s score from 63.6% to 85.6% in development.
- **Limits** · These are local evaluations with external models. The exact model, prompt and judge affect the result. The repository includes the harness and aggregate scores. The two judges used the same account.

## Public retrieval

| Dataset | Evidence requested | Found |
|---|---|---:|
| LongMemEval-S, hash index | All labeled sessions in the top 10 | 90.0% |
| LoCoMo, BGE-small | All labeled turns in the top 20 | 64.85% |
| LoCoMo, BGE-small | Include four neighboring turns on each side | 86.15% |

The extra turns often include the reply to a matched question. With that window, LoCoMo multi-hop retrieval still found all required evidence in only 41.49% of cases.

## Private memory checks

[One private history](memory_system.md#benchmark-snapshot) supplied two small suites. Each included 25 answerable items from the oldest 30% of the history and four unanswerable controls. No private data ships with the repository.

| BGE-small ONNX index, local quotes | Masked identifier | Original user question |
|---|---:|---:|
| Identifier in top 8 messages | 24/25 | 12/25 |
| Answer contained the identifier | 23/25 | 22/25 |
| Citation contained the evidence | 23/25 | 23/25 |
| Correct refusals | 3/4 | 3/4 |

Using two neighboring turns on either side brought all 25 original replies into view. The hash index scored 25/25 on the simpler masked-identifier task. These narrow tests give no guarantee of perfect recall.

<details>
<summary>Evaluate an existing private database offline</summary>

The first suite masks an identifier in a past reply. The second asks the original user question and checks for that identifier in the answer. Generated suites contain fragments of private conversations. Use a populated database with timestamped dialogue. Add `--kind questions` to the first command to try the second suite with a new output path.

```bash
db=memory_results/history.sqlite3
python -m memory.old_facts --db "$db" --out memory_results/old.jsonl
python -m memory --db "$db" eval memory_results/old.jsonl --reader extractive --top-k 8
```

For [your own suite](../memory/eval.py), put one question per line in a JSONL file. Replace the path in the `eval` command and use a database containing the relevant source. For example, try these rows with the [demo note](memory_system.md#quick-start).

```jsonl
{"question":"What is the dashboard color code?","expected":"640645","answerable":true}
{"question":"What is the warehouse door number?","answerable":false}
```

The local evaluator reports retrieval, answer matches, citations, refusals and timing. The optional [judge adapter](../memory/judge.py) sends questions, expected answers and replies to a configured endpoint. Use public data for that step.

</details>

## Reproduce the public evaluations

Use the [memory setup](memory_system.md#quick-start) and fresh databases inside `memory_results/public/`. Get `longmemeval_s_cleaned.json` from `xiaowu0162/longmemeval-cleaned` and `locomo10.json` from LoCoMo. Configure `BGE_DIR` with the quantized ONNX model and tokenizer. See the data hashes below.

**1. Build and evaluate the indexes locally.**

```bash
p=memory_results/public
mkdir -p "$p"
uv pip install -r memory/requirements-onnx.txt
python -m memory.benchmarks.longmemeval build --db "$p/lme.sqlite3" \
  --data "$p/longmemeval_s_cleaned.json" --per-type 0 --embedder hash
python -m memory.benchmarks.longmemeval eval --db "$p/lme.sqlite3" \
  --data "$p/longmemeval_s_cleaned.json" --per-type 0 --message-k 50
python -m memory.benchmarks.locomo build --db "$p/locomo.sqlite3" \
  --data "$p/locomo10.json" --embedder bge-onnx --model-path "$BGE_DIR"
python -m memory.benchmarks.locomo eval --db "$p/locomo.sqlite3" \
  --data "$p/locomo10.json" --top-k 20 --context-radius 4
```

**2. Prepare the questions and evidence.**

```bash
python -m memory.benchmarks.codex_eval prepare --benchmark longmemeval \
  --db "$p/lme.sqlite3" --data "$p/longmemeval_s_cleaned.json" --out "$p/lme.jsonl" \
  --session-diverse --top-k 12 --neighbors 2 --max-sessions 14 \
  --base-evidence-chars 10000 --max-evidence-chars 22000 \
  --session-user-chars 1200 --session-user-message-chars 350
python -m memory.benchmarks.codex_eval prepare --benchmark locomo \
  --db "$p/locomo.sqlite3" --data "$p/locomo10.json" --out "$p/locomo.jsonl" \
  --top-k 12 --neighbors 4 --max-evidence-chars 6000
```

**3. Optional external grading.** The following commands send public examples to a logged-in Codex CLI and consume account usage. **Never use private input here.** Set `JUDGE_MODEL` to an available model and record both model versions. Run once per dataset, changing `name` to `locomo` for the second run.

```bash
name=lme
file="$p/$name"
python -m memory.benchmarks.codex_eval answer --in "$file.jsonl" \
  --out "$file.answers.jsonl" --batch-size 25 --resume
python -m memory.benchmarks.codex_eval judge --prepared "$file.jsonl" \
  --answers "$file.answers.jsonl" --out "$file.judged.jsonl" \
  --model "$JUDGE_MODEL" --batch-size 50 --resume
python -m memory.benchmarks.codex_eval report --prepared "$file.jsonl" \
  --answers "$file.answers.jsonl" --judged "$file.judged.jsonl" --out "$file.report.json"
```

Check the judged count before quoting a percentage. When comparing judges on the same answers, use a different judgment file for each model.

## MemoryAgentBench

The [QA harness](../memory/benchmarks/memoryagentbench.py) and [summary scorer](../memory/benchmarks/infbench_sum.py) cover 3,671 items. The 3,071 extraction and QA items scored 0.857 substring exact match. The 300 LongMemEval items reuse answers from the full run and scored 0.553 on substring match and 0.863 with the judge.

<details>
<summary>Scores by task, scoring differences and reproduction</summary>

| MemoryAgentBench cell | Questions | Substring EM | Exact EM | Mean F1 | Notes |
|---|---:|---:|---:|---:|---|
| EventQA (full + 64k + 128k) | 1,500 | 0.959 | 0.959 | 0.959 | 0.934 / 0.982 / 0.960 |
| RULER-QA (qa1 + qa2) | 200 | 0.760 | 0.645 | 0.753 | qa1 0.950, qa2 0.570 |
| FactConsolidation (all 8) | 800 | 0.651 | 0.650 | 0.651 | single-hop 0.982, multi-hop 0.320 |
| ICL (5 datasets) | 500 | 0.928 | 0.926 | 0.926 | 0.890–0.950 per dataset |
| detective_qa | 71 | 0.817 | 0.817 | 0.817 | LRU multiple-choice |
| recsys_redial | 200 | — | — | — | recall@1 0.061 / @5 0.121 / @10 0.179 |
| infbench_sum | 100 | — | — | — | simplified judge with recall 0.403 / precision 0.414 / F1 0.390 |

The recommendation task uses normalized title matching. Summaries use 30 sampled chunks and one combined judge. Those two protocols differ from the official scoring procedures. The direct runs used a hash index with BM25 and trigram search.

**Example commands** · Place the four public Parquet files in the directory below. The answer, generation and judging steps use Codex CLI and consume account usage. Use public data only.

```bash
uv pip install -r memory/requirements-mabench.txt
data=memory_results/memoryagentbench/data
db=memory_results/mabench.sqlite3
file=memory_results/ruler
python -m memory.benchmarks.memoryagentbench ingest --data-dir "$data" --db "$db" \
  --sources ruler_qa,factconsolidation,detective_qa,icl_
python -m memory.benchmarks.memoryagentbench prepare --db "$db" --data-dir "$data" \
  --sources ruler_qa --out "$file.jsonl"
python -m memory.benchmarks.memoryagentbench answer --in "$file.jsonl" \
  --out "$file.answers.jsonl" --batch-size 10 --resume
python -m memory.benchmarks.memoryagentbench report --prepared "$file.jsonl" \
  --answers "$file.answers.jsonl" --out "$file.report.json"
```

For the 100 summary items, use the same public data directory.

```bash
file=memory_results/infbench
python -m memory.benchmarks.infbench_sum prepare --data-dir "$data" \
  --out "$file.jsonl" --chunks-per-book 30
python -m memory.benchmarks.infbench_sum generate --in "$file.jsonl" \
  --out "$file.answers.jsonl" --resume
python -m memory.benchmarks.infbench_sum judge --prepared "$file.jsonl" \
  --answers "$file.answers.jsonl" --out "$file.judged.jsonl" --resume
python -m memory.benchmarks.infbench_sum report --judged "$file.judged.jsonl" \
  --out "$file.report.json"
```

</details>

<details>
<summary>Dataset fingerprints (SHA-256)</summary>

```text
79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4  locomo10.json
d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442  longmemeval_s_cleaned.json
56c3cd80fb6731a3e53cd1a6be3148f54df60ff2d290ee50e28f8acebf9655c1  Accurate_Retrieval-00000-of-00001.parquet
24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45  Conflict_Resolution-00000-of-00001.parquet
5ab175461954db67770d4a4cb69e569b513ebb96aceb9ee79b57f67488bcd539  Long_Range_Understanding-00000-of-00001.parquet
5338753be48f925d03318eed66117286e3489025fabe050a547bd086cd7d79c0  Test_Time_Learning-00000-of-00001.parquet
```

The four Parquet files are from `ai-hyz/MemoryAgentBench`. Keep datasets, SQLite stores and generated answers out of Git.

</details>
