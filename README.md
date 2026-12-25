# KV Rebuild

**1.31M tokens with full attention in 2.25 GB of RAM.**<br>
**4M tokens with local attention. The entire token history fits in 2.93 MB.**

Qwen2.5-1.5B · MLX · M5 MacBook Air · No retraining

| Tokens · attention | Full attention in RAM (est.) | KV Rebuild peak RAM | Context storage |
|---|---:|---:|---|
| [1,310,720 · Full](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) | 🔴 **40.67 GB** | 🟢 [**2.25 GB**](runs/research/probe-1310720-after.time) | **28.20 GB** KV on disk |
| [4,194,304 · Local](docs/method.md#memory-at-4m-tokens) | 🔴 **123.35 GB** | 🟢 [**3.44 GB**](runs/continuous.time) | **5.57 MB** archive + active KV |

Estimates count BF16 weights + full KV. Process peaks include runtime overhead and exclude the system file cache.

- **1.31M** · Read keys and values from disk without rerunning the input. [11.31 s](runs/research/probe-1310720-after.json) median to first prediction after setup.
- **4M** · **2.93 MB** Python archive + **2.64 MB** active KV (92 positions). [Full attention at 4M is in progress.](docs/status-attention.md)

## What have we verified?

- [**4,194,304/4,194,304** token IDs](docs/method.md#storage-and-validation) recovered in order.
- [**71/71** sampled local KV states](docs/method.md#full-run-on-python-source) rebuilt bit for bit.
- [**28/28** layers and **12/12** predictions](runs/research/attention-1310720.json) matched the 1.31M full-attention reference.
- [**32/32** synthetic job lookups](docs/replay.md) returned the right code or color in **552 ms** (median).
- [**61/64** paraphrased questions](docs/semantic_rewind.md) led to the right passage in 4M tokens.

## Long-term memory

- Search chats and notes locally. [Reopen each citation](docs/memory_system.md#quick-start) word for word.
- Verified [**28,675 messages** · **8.22M tokens**](docs/memory_system.md#benchmark-snapshot) from a private history.
- An external reader scored [**84.4%** on LongMemEval-S and **71.7%** on LoCoMo](docs/memory_system.md#strong-reader-evaluation-through-codex-cli-public-benchmarks-only) with a separate judge.

## Quick start

[Setup and 8K demo](docs/method.md#reproduce) · [Run local memory](docs/memory_system.md#requirements) · [Connect via MCP](docs/memory_system.md#mcp-tools) · [Reproduce 1.31M](docs/full_reference.md#run-a-checked-build-with-one-command) · [All benchmarks](docs/benchmarks.md)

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

[BSD with attribution](LICENSE) · Please cite [KV Rebuild](CITATION.cff) · [Inspiration](https://x.com/tactical_nook/status/2135265493003153598)
