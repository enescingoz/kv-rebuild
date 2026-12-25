# KV Rebuild

[@tactical_nook’s 4M test](https://x.com/tactical_nook/status/2135265493003153598) reported [7 MB of active key–value (KV) cache](https://pbs.twimg.com/media/HaH8gDoWEAAR2pd.png?name=orig). We built KV Rebuild to test that target on a laptop and keep old passages searchable after they leave the cache.

> We streamed **4,194,304 tokens** of Python through **Qwen2.5-1.5B on an M5 MacBook Air** at **3.44 GB peak RAM**. With local attention, the active cache and archive together used **5.57 MB**, below the **7 MB** target. We recovered **every input token** and rebuilt past local KV states on demand.
>
> At **1,310,720 tokens**, we ran **full attention**. The model and full cache would take an estimated **40.67 GB** in RAM. Loading one layer at a time from disk kept peak inference RAM at **2.25 GB**. We matched **all 12 tested predictions exactly** without rerunning the entire history for each question.
>
> **Open source. Reproducible. No retraining required.**

| Tokens · attention | Full attention in RAM (est.) | KV Rebuild peak RAM | Context storage |
|---|---:|---:|---|
| [1,310,720 · Full](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) | 🔴 **40.67 GB** | 🟢 [**2.25 GB**](runs/research/probe-1310720-after.time) | **28.20 GB** KV on disk |
| [4,194,304 · Local](docs/method.md#memory-at-4m-tokens) | 🔴 **123.35 GB** | 🟢 [**3.44 GB**](runs/continuous.time) | **5.57 MB** archive + active KV |

- **4M local attention** · **2.93 MB** for the token archive + **2.64 MB** for 92 active positions. A [full BF16 KV cache](docs/method.md#memory-at-4m-tokens) alone would take **120.26 GB**.
- **RAM** · Estimates include model weights and full KV. Measured process peaks include runtime overhead and exclude the system file cache.

## What have we verified?

| Feature | Evidence | Status | Proof |
|---|---|---|---|
| **Full attention** | • **28/28** layers matched at 1.31M<br>• **12/12** predictions and **1,823,232** logits matched | 🟢 1.31M verified<br>🟡 [4M in progress](docs/status-attention.md) | [Results](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) · [Run](docs/full_reference.md#run-a-checked-build-with-one-command) |
| **Lossless storage** | • **4,194,304/4,194,304** IDs restored in order<br>• Checked against **961** Python files | 🟢 Verified | [Results](runs/research/inputs-4194304.json) · [Run](docs/full_reference.md#verify-the-4m-input-without-a-model-forward-pass) |
| **Local KV replay** | • **71/71** sampled states matched bit for bit<br>• At most **1,920** positions replayed per block | 🟢 Verified | [Results](docs/method.md#full-run-on-python-source) · [Run](docs/method.md#continuous-audit-and-restart) |
| **Search across 4M** | • **32/32** exact-ID questions answered correctly<br>• [**61/64**](runs/overnight/semantic-stream.json) passages found by paraphrase (**95.3%**) | 🟢 Tested | [IDs](docs/replay.md) · [Paraphrases](docs/semantic_rewind.md) |
| **Conversation history** | • Private archive · **28,675 messages**, **8.22M tokens**<br>• Citations reopen the original text byte for byte | 🟢 Verified | [Results](docs/memory_system.md#benchmark-snapshot) · [Try it](docs/memory_system.md#quick-start) |
| **Answers from memory** | • **84.4%** on LongMemEval-S<br>• **71.7%** on LoCoMo | 🟢 Benchmarked | [Scores](docs/benchmarks.md#reliable-long-term-memory-goal-1) · [Run](docs/memory_system.md#strong-reader-evaluation-through-codex-cli-public-benchmarks-only) |

- **Memory scores** · LongMemEval-S and LoCoMo used an external reader and a separate judge. The 95.3% result measures passage retrieval.
- **Full attention** · We extrapolated beyond Qwen’s 131,072 positions. Predictions matched the reference even when the model repeated itself.

<details>
<summary>What did our first 4M cache-only test recover?</summary>

In a separate [cache-only test](docs/kv-only.md#one-continuous-stream), we hid five codes in 4M synthetic tokens. The selector kept five passages.

- [**5/5** codes](runs/kv_only/stream.json) recovered with the original questions.
- [**3/5**](runs/kv_only/replay.json) recovered after rewording.
- [**0/5**](docs/kv-only.md#test-recall-after-a-restart) recovered after removing those passages.

That test measured recall of five facts. The lossless archive keeps every input ID. Its size depends on the input. [Random IDs](docs/method.md#storage-and-validation) needed **9.03 MB** for the archive alone.

</details>

## How fast is a query?

- **4M lookup** · [552 ms](docs/replay.md#time-from-question-to-answer) median to answer a synthetic job-ID question from a prepared archive, with Qwen loaded.
- **1.31M full attention** · [11.31 s](runs/research/probe-1310720-after.json) median to first prediction after setup. Each prediction reads **28.20 GB** of packed KV.

## Check the results

[4M raw results](runs/continuous.json) · [RAM log](runs/continuous.time) · [Lookup timings](runs/comparisons/lookups.json) · [1.31M verification](runs/research/attention-1310720.json) · [All benchmarks](docs/benchmarks.md)

Audit the saved reports with Python 3.11+ from the repository root. No GPU or model download required.

```bash
PYTHONPATH=experiments python3 -m unittest test_benchmark_tables test_attention_results
```

To use KV Rebuild with your own data, [import chats and notes](docs/memory_system.md#quick-start) and search them locally.

[MLX setup and 8K demo](docs/method.md#reproduce) · [Repeat the 4M stream](docs/method.md#continuous-audit-and-restart) · [Run local memory](docs/memory_system.md#requirements) · [Connect via MCP](docs/memory_system.md#mcp-tools)

<details>
<summary>Full-attention checks at 1.31M and 131K tokens</summary>

### 1,310,720 tokens

Run the [anchored benchmark](docs/full_reference.md#run-a-checked-build-with-one-command) with `--through 1310720` to stop here.

- MLX loads one layer and one KV head at a time. Each prediction reads the full 28.20 GB cache.
- The [reference](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) reused a verified 1,048,576-token prefix and independently recomputed the next 262,144 positions.
- Qwen's configured window is 131,072 tokens. Beyond it, outputs were repetitive even when the numbers matched exactly.

| Qwen2.5-1.5B · BF16 | Fully in RAM, estimated | KV Rebuild, measured |
|---|---:|---:|
| **Inference RAM at 1,310,720 tokens** | 🔴 **40.67 GB** | 🟢 [**2.25 GB peak**](runs/research/probe-1310720-after.time) |
| Packed KV on disk | — | [**28.20 GB**](runs/research/seg-1310720.json) |

| 1,310,720-token benchmark | Result |
|---|---:|
| [Median time after setup, first prediction / four predictions](runs/research/probe-1310720-after.json) | 11.31 s / 29.25 s |
| [Layers with matching KV digests](runs/research/audit-1310720.json) | 🟢 **28/28** |
| [New final hidden rows matched](runs/research/hidden-1310720.json) | **262,144/262,144** |
| [Greedy predictions matched across three prompts](runs/research/chain-1310720.json) | 🟢 **12/12** |
| [BF16 logits / hidden values matched by digest](runs/research/attention-1310720.json) | **1,823,232 / 66,048** |

### Stock Qwen vs KV Rebuild

Both runs used full attention at Qwen's configured limit.

| Measurement | [Stock Qwen](runs/overnight/native-reference.json) | KV Rebuild |
|---|---:|---:|
| Input tokens | 131,072 | 131,072 |
| Peak process memory, reference / staged build | 🔴 [7.63 GB](runs/overnight/native-reference.time) | 🟢 [1.27 GB](runs/research/seg-131072.time) |
| Peak process memory, separate query batch | — | 🟢 [0.90 GB](runs/research/seg-131072-query.time) |
| Dense KV stored on disk | 0 GB | [2.82 GB](runs/research/seg-131072.json) |
| Layers with matching keys and values | Reference | **28/28** |
| Greedy predictions matched | Reference | [**60/60**](runs/research/seg-131072-query.json) |
| BF16 logits matched by digest | Reference | **9,116,160/9,116,160** |
| Retraining required | No | No |

</details>

[BSD with attribution](LICENSE) · Please cite [KV Rebuild](CITATION.cff)
