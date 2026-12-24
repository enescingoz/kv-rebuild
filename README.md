# KV Rebuild

**4 million tokens on a MacBook Air · 5.57 MB for history and active KV · 3.44 GB peak memory**

KV Rebuild tests **on-demand KV cache reconstruction** for long-context inference with Qwen2.5-1.5B and MLX on Apple Silicon.

- **Stream** Python source through Qwen with local attention. Keep at most 92 positions in the active key–value (KV) cache.
- **Save** every token ID in a lossless archive as older KV entries leave the cache.
- **Rebuild** a block anywhere in the stream by replaying [at most 1,920 input positions](docs/method.md#why-a-seek-works).

[Run the demo](docs/method.md#reproduce) · [Reconstruction code](experiments/cone.py) · [4M benchmark](experiments/check_seek.py) · [Raw results](runs/continuous.json) · [Cite](CITATION.cff)

## What works on dev?

| Status | Test | Measured result |
|---|---|---|
| 🟢 [Find and resume](docs/semantic_rewind.md) | Locate a paraphrased assignment in 4M tokens and branch Qwen there | **61/64** correct locations. All 976 predictions at those locations matched a continuous local run. **4.31 GB** peak. |
| 🟢 [Replay by offset](docs/semantic_rewind.md) | Give Qwen the right position, including the three search misses | **64/64** exact local states. No full-stream prefill for a lookup. |
| 🟢 [Live conversation replay](docs/public_qa.md#live-search-rewind-and-inference) | Search a prepared 4M archive, rewind and continue | **38/39** evidence hits on single-session questions. **4.12 GB** peak, **1.51 s** median through four predictions. |
| 🟡 [Conversation memory](docs/public_qa.md) | Search LongMemEval-S and answer from retrieved passages | **461/470** complete evidence sets in the top ten within the correct history, **345/470** in mixed archives. Reading the top five gave **110/470** exact text matches. |
| 🟢 [Full attention at 131,072](docs/dense_archive.md) | Compare disk-backed inference with stock Qwen | **28/28** KV layers and **60/60** sampled predictions matched. [**1.27 GB** build peak, **0.95 GB** batch query peak](docs/staged_attention.md#one-kv-head-at-a-time). **3.76 GB** of KV on disk. |
| 🟡 [Beyond the configured limit](docs/staged_attention.md) | Extend dense attention to **1,179,648** tokens | **4.94 GB** peak during the first million, **3.44 GB** for the append. **33.82 GB** of dense KV on disk. No independent stock reference at that length. |
| 🔴 [Full attention at 4M](docs/first_layer.md) | Match the entire model under 5 GB | Only **layer 1 of 28** checked at 4M. No whole-model result. |

**Which path should I use?**

- [Local replay](docs/semantic_rewind.md#try-a-branch) keeps a small archive. Median search to state ready was **1.01 s** on synthetic assignments. Across two sets, full local replay answered **121/128** correctly. Rereading the visible tokens was faster and got **120/128**.
- [Dense replay](docs/dense_archive.md#branch-on-your-own-file) keeps the full prefix KV on disk. Try your own file up to 131,072 tokens. Each prediction still reads the prefix.
- [Storage and timing](#how-much-memory-did-4m-tokens-use) below describe the original 4M **local** experiment. The dense experiments have separate budgets.

<details>
<summary>Earlier retrieval and replay benchmarks</summary>

**A · Can we find the right facts?** Search the lossless archive, then read the original passages. The reader never receives the expected answer or its location.

| Task | Result |
|---|---|
| [Exact IDs](docs/indexed_lookup.md) | **1,024/1,024** answer fields correct. Median 397 ms. |
| [Changed facts](docs/event_memory.md) | **32/32** timeline and **32/32** two-hop questions correct with evidence on both 4M archives. |
| [Descriptions sharing no words with the evidence](docs/role_search.md) | **61/64** on a fresh set with two-way ranking, **56/64** one-way. Median 535 ms for two-way. |
| [LongMemEval-S retrieval](docs/conversation_search.md) | All required sessions in the top five for **432/470** questions within their histories and **266/470** in mixed 4M archives. |

The first three use synthetic facts in Python. The event reader uses explicit rules for jobs, dates and teams. The earlier public benchmark measures retrieval alone. These tests use separate search indexes and do not require KV reconstruction.

**B · Can we predict at a known offset?** A fresh process opened the 2.93 MB archive, loaded Qwen and predicted at the end in **4.95 s**. Preparing the archive took **8.66 s**. The model skipped the full 4M-token prefill.

| Task | Result |
|---|---|
| [Predict at six checkpoints through 4M](docs/direct_seek.md#check-against-a-continuous-run-from-token-zero) | **192/192** generated tokens and **29,171,712/29,171,712** BF16 logits matched the uninterrupted run. |
| [Rebuild six nearby blocks](docs/seek_many.md) | **1.59 s vs 5.74 s** independently (3.61×). No gain for dispersed blocks. |
| [Rebuild one block layer by layer](docs/wavefront.md) | 12/12 blocks matched. No standalone speedup (919 vs 904 ms). |

The [uninterrupted run](runs/dev/continuous-full.json) peaked at **3.48 GB**. It verified the predictions independently from token zero. Both paths use local attention.

</details>

## What survives KV cache eviction?

| Status | Test | Result |
|---|---|---|
| 🟢 Storage | [Decode every token](runs/continuous.json) | **4,194,304 / 4,194,304** IDs matched in order |
| 🟢 Replay | [Rebuild local states](docs/method.md#full-run-on-python-source) | **71/71** sampled blocks matched the local run bit for bit |
| 🟢 Lookup | [Find an exact job ID](runs/comparisons/lookups.json) | **32/32** correct · 14 access codes and 18 colors |
| 🟡 Open | Ask without an ID | [Early results on synthetic records](docs/history.md). General recall remains unproven. |

**Is this lossless KV cache compression?** No. The archive preserves every token ID. Qwen rebuilds local states and never attends to all 4M tokens at once. On [the same 131,072 input tokens](docs/dense_archive.md#does-exact-local-replay-reproduce-full-attention), local and full attention chose different next tokens at **55 of 256** sampled positions.

## How much memory did 4M tokens use?

| Qwen2.5-1.5B · BF16 | [Full attention, projected](docs/method.md#memory-at-4m-tokens) | [KV Rebuild, local attention](runs/continuous.json) |
|---|---:|---:|
| Model weights | 3.087 GB | 3.087 GB |
| Active KV cache | ![120.26 GB](docs/assets/full-kv.svg) | 2.64 MB |
| Compressed token history | — | 2.93 MB |
| **Weights + context** | ![123.35 GB](docs/assets/full-total.svg) | ![3.093 GB](docs/assets/local-total.svg) |
| **[Measured peak process footprint](runs/continuous.time)** | — | ![3.44 GB](docs/assets/peak-memory.svg) |

- **Measured on an M5 MacBook Air** · 3.093 GB for weights, archive and active KV. The process peaked at **3.44 GB** including runtime overhead.
- **Projected for full attention** · 120.26 GB of KV (112 GiB), or **123.35 GB** with weights. Stock Qwen is configured for 131,072 positions. We extrapolated to 4M.
- **Why 5.57 MB?** The Python archive took 2.93 MB and active KV took 2.64 MB. [Random token IDs](docs/method.md#storage-and-validation) needed 9.03 MB for the archive alone.

## How fast is a lookup across 4M tokens?

> **What is the access code for job `ZX733048`?**
>
> **`640645`** · [Found at token 4,004,769 and answered by rereading in 536 ms](runs/comparisons/lookups.json#L797-L807)

- **[82 minutes](runs/continuous.time)** for the full Python stream and 71 reconstruction checks. Lookups skip that pass.
- **32 questions** sampled from 4,096 synthetic records in a separate 4M archive. Timing starts with Qwen loaded and the archive ready.

| [Median time from question](docs/replay.md#time-from-question-to-answer) | Reread 25 tokens | Rebuild local KV |
|---|---:|---:|
| Exact ID found | 344 ms | 345 ms |
| Passage ready for generation | 382 ms | 1,445 ms |
| **Answer complete** | **552 ms** | **1,831 ms** |

- **For answers**, rereading was faster on all 32 queries. Each took under 600 ms.
- **For state recovery**, all 100,622,336 sampled KV and hidden-state values matched bit for bit.
- **For a known block**, median replay took **1.23 s**. In a [12-position comparison](docs/replay.md), selective replay took 1.25 s versus 2.44 s for full replay (**1.95× speedup**).

## Try it yourself

- [8K demo](docs/method.md#reproduce) · Two different access codes leave [identical cached states](runs/distinguish.json). Replay recovers both.
- [4M benchmark](docs/method.md#continuous-audit-and-restart) · Verify every token, compare states and measure peak memory.

Run the checks with the [pinned environment and base weights](docs/method.md#reproduce). The suite audits the saved measurements and runs short model controls. The linked benchmark commands above regenerate the long runs.

```bash
CHECK_MODEL=1 python -m unittest discover -s experiments -v
```

## License and citation

- [BSD with attribution](LICENSE) · If you redistribute the software, retain the acknowledgment in clause 4 and follow the other license terms.
- Please cite [KV Rebuild](CITATION.cff).

---

**Inspiration** · [@tactical_nook’s 4M test](https://x.com/tactical_nook/status/2135265493003153598) reported 7 MB of active KV. Our independent test counts the archive too. [Separate 100M post](https://x.com/tactical_nook/status/2135278612009947257).
