# KV Rebuild

**Full attention over 1,310,720 tokens on an M5 MacBook Air**

| Qwen2.5-1.5B · BF16 | Fully in RAM, estimated | KV Rebuild, measured |
|---|---:|---:|
| **Inference RAM at 1,310,720 tokens** | 🔴 **40.67 GB** | 🟢 [**2.25 GB peak**](runs/research/probe-1310720-after.time) |
| Packed KV on disk | — | [**28.20 GB**](runs/research/seg-1310720.json) |

- **Fully in RAM** · [3.09 GB of weights + 37.58 GB of unpacked KV](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor), before runtime overhead.
- **KV Rebuild** · MLX loads one layer of weights and one key–value (KV) head at a time. The process peak includes weights, buffers and runtime. It excludes the system file cache.
- **Trade-off** · Each prediction scans all 28.20 GB of packed KV without running the model over the input again.

| 1,310,720-token benchmark | Result |
|---|---:|
| [Median time after setup, first prediction / four predictions](runs/research/probe-1310720-after.json) | 11.31 s / 29.25 s |
| [Layers with matching KV digests](runs/research/audit-1310720.json) | 🟢 **28/28** |
| [New final hidden rows matched](runs/research/hidden-1310720.json) | **262,144/262,144** |
| [Greedy predictions matched across three prompts](runs/research/chain-1310720.json) | 🟢 **12/12** |
| [BF16 logits / hidden values matched by digest](runs/research/attention-1310720.json) | **1,823,232 / 66,048** |

- **Verification** · A two-head reference reused the [verified 1,048,576-token prefix](docs/full_reference.md#two-independent-builds-at-1048576-tokens), recomputed the next 262,144 positions and checked four predictions per prompt.
- **Limit** · Qwen is configured for 131,072 positions. We extrapolated beyond that window. The outputs were repetitive, so the matches establish numerical agreement only.

[Benchmark and test results](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) · [Reproduce the run](docs/full_reference.md#run-a-checked-build-with-one-command) · [All benchmarks](docs/benchmarks.md) · [Cite](CITATION.cff)

**Separate 4M experiment** · With [local attention](docs/method.md), we saved every Python token ID and kept at most 92 KV positions. The archive and active KV used **5.57 MB** together. The process peaked at **3.44 GB**. [Full attention at 4M is in progress.](docs/status-attention.md)

## What have we verified?

| Capability | Evidence | Status |
|---|---|---|
| [Lossless token storage](docs/method.md#storage-and-validation) | All **4,194,304** Python token IDs recovered in order | 🟢 Verified |
| [Semantic retrieval](docs/semantic_rewind.md) | **61/64** reworded assignments located in 4M tokens | 🟢 Demonstrated |
| [Bit-exact local KV reconstruction](docs/method.md#full-run-on-python-source) | **71/71** sampled blocks matched the continuous local run | 🟢 Verified |
| [Skip full-history inference at a known offset](docs/direct_seek.md) | At most **1,920** input positions replayed. **192/192** predictions matched at six checkpoints | 🟢 Verified |
| [Integrated search and inference (A+B)](docs/public_qa.md#live-search-rewind-and-inference) | **38/39** evidence hits on single-session questions. **4.12 GB** peak, **1.51 s** median through four predictions | 🟢 Demonstrated |
| [Reliable general memory](docs/time_memory.md#did-the-reader-use-later-messages) | With a strict time cutoff, **360/429** eligible prompts included marked evidence from every required session. **140** answers matched the reference text, **91** also cited all required sessions with marked turns. | 🟡 Open |
| [Full-attention equivalence at 4M](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) | At **1,310,720** extrapolated positions, **28/28** K/V layers and **12/12** predictions matched a two-head reference anchored at 1M. At 4M we have checked [the first layer](docs/first_layer.md#can-both-heads-fit-at-4m). | 🔴 Open |

- [**Search a shared 4M timeline**](docs/timeline.md#what-changes-when-we-search-for-the-relationship) · **17/32** fresh synthetic stories passed five checks each, up from **9/32** with word search. The new reader made four stale guesses. The archive and both indexes used **5.57 MB** on repetitive text.
- [**Two facts after an update**](docs/bridge_memory.md#do-the-fixes-carry-over-to-new-stories) · On 40 fresh synthetic stories, a dated join got **131/200** answers with both source quotes and declined **154/160** missing facts. Six stale answers came from two missed names.
- [**Where memory fails**](docs/time_memory.md#how-much-did-the-marked-messages-help) · On 402 questions, giving the reader the benchmark-marked messages raised exact answers from **137 to 161**. On a [separate LoCoMo test](docs/cited_reader.md#what-did-the-reader-answer), normal retrieval and reading produced **10/78** exact answers. Both scores use local text matching.
- [**When facts change**](docs/time_memory.md) · On two synthetic facts in a 4M archive, the reader declined both questions before the facts appeared and answered all four later questions with citations. A separate test swapped timestamps and got **8/8** correct.
- [**Counting across messages**](docs/amount_memory.md) · On 32 fresh synthetic histories, the count reader gave **12/21** correct numbers and declined **10/11** ambiguous cases. It declined all 98 LongMemEval count questions.
- [**Skipping disk reads at 262K**](docs/page_selection.md#can-we-avoid-reading-those-pages) · Three separate requests read **4.34% less** compressed data with **12/12** prediction records unchanged. The extra files cost 1.21 GB. A [separate simulation](docs/page_selection.md#does-the-gap-rule-transfer-to-new-prompts) matched **24/24** records on fresh prompts. This is a heuristic with no guarantee on future queries.
- [**4M buffer test**](docs/attention_checks.md#can-the-decoder-run-all-28-layers-with-4m-sized-buffers) · Repeating 1M cached positions four times let all 28 layers run two steps at **3.00 GB** peak. This synthetic input tests capacity only. Exact predictions on a real 4M history remain unverified.
- [**First full-attention prediction at 262K**](docs/attention_checks.md#can-we-verify-the-archive-and-answer-in-one-pass) · Combining verification and inference cut packed reads from **16.92 to 5.64 GB** and mean time from **15.97 to 12.92 s** on one prompt. Later tokens still need a full cache scan.

## What can we recover from the 4M archive?

A cue is an exact sequence of token IDs from the archive. In this test, [quote search](docs/passage_use.md#if-we-already-have-an-exact-quote) copied up to 32 following tokens that **all occurrences** agreed on. It needed no model weights.

| With a 32-token cue at 1,024 sampled positions | [Result](runs/research/quote-trial.json) |
|---|---:|
| Recovered the next token | **1,010/1,024** |
| Recovered all 32 following tokens | **804/1,024** |
| Returned tokens matching the original | 🟢 **27,957/27,957** |

- **Speed** · One scan took **2.05 seconds** for 4,096 requests across four cue lengths (4, 8, 16 and 32 tokens). Timing excludes archive verification and sampling.
- **Limits** · With 32-token cues, 14 positions had no agreed next token. This measures copying stored text. Answering a paraphrased question still requires finding and interpreting the right evidence.

## Can Qwen use a long history?

We tested three 512-token Python blocks after **262,144 earlier tokens**, twice Qwen’s configured window. Each block gave us 511 next-token predictions using the true preceding tokens. We also tested the blocks alone.

| [Attention during prediction](docs/rotary_distance.md) | Correct next tokens | Accuracy |
|---|---:|---:|
| Unmodified Qwen, full history | 134/1,533 | 🔴 **8.74%** |
| Only the latest 16,384 keys visible | 688/1,533 | 🟡 **44.88%** |
| Adjusted older keys, full history | 1,005/1,533 | 🟢 **65.56%** |
| Fresh start, no earlier history | 1,183/1,533 | **77.17%** |

- **What changed** · We shortened the apparent distance to keys older than 16,384 tokens on 24 of 64 rotary pairs. Accuracy improved on all three blocks without retraining. This changes predictions, so we test exact agreement with Qwen separately.
- **Rare identifiers** · In a separate test on the same 262,144-token history, we chose eight unique 32-token cues. [Archive lookup recovered 8/8 identifiers](docs/passage_use.md). Unmodified and adjusted Qwen each predicted **0/8** correctly.

## Stock Qwen vs KV Rebuild

**Full attention at 131,072 tokens.** The disk-backed reader reproduced every sampled prediction with the original BF16 weights.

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

- **How we measured memory.** Stock ran prefill and 15 prompts in one process. KV Rebuild [built the packed cache and reopened it](docs/segmented_dense.md) in separate processes. These peaks exclude the OS file cache.
- **What it costs.** The packed batch took **14.99 s** after opening. For single prompts at 130,560 tokens, four predictions took a median **0.80 s** with stock Qwen and **2.03 s** with our [uncompressed direct reader](docs/packed_attention.md).
- **Beyond the configured window.** At [262,144 tokens](docs/extended_cache.md), an independent full-width run matched **28/28 KV layers, 12/12 predictions and 1,823,232 logits** by digest. We kept Qwen’s original rotary settings and extrapolated positions.
- **Warm queries at 262,144.** Median **1.61 s** to first prediction and **2.20 tokens/s** afterward on three four-token prompts. Peak process memory was **3.65 GB** with **5.64 GB** of KV on disk. Each prediction still reads the full cache.
- **At [524,288 tokens](docs/scaling.md)**, all readers matched the same 12 predictions using shared KV. The best median time to first prediction rose to **3.30 s**, with **11.28 GB** of KV on disk.
- **At [786,432 tokens](docs/scaling.md#extending-to-786432)**, the packed build covered all 28 layers and used **16.92 GB** on disk. Unmodified Qwen scored [4.50%](docs/position_quality.md) on the three Python blocks.
- **At [917,504 tokens](docs/attention_checks.md#what-survives-a-full-disk-read)**, we decoded **19.74 GB** of packed KV. All **392/392** saved fingerprints matched across 28 layers and seven checkpoints. This checks storage integrity.
- **At [1,048,576 tokens](docs/full_reference.md#predictions-after-each-verified-prefix)**, two builds agreed on all **28 layers**. The decoder matched **1,823,232 logits** by digest. [Split-head queries](docs/full_reference.md#what-does-a-query-cost-at-1m) peaked at **2.00 GB** with **22.56 GB of KV on disk**. Median time to first prediction was **26.39 s** after setup.
- **At [1,179,648 tokens](docs/staged_attention.md)**, an earlier dense run used **33.82 GB** of KV files. Its extended checks reused historical KV.
- **At [1,310,720 tokens](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor)**, all [560 packed KV checks](runs/research/readback-1310720.json) passed across ten segments. The reader opened the archive in **13.51 s**. A separate 512-row control took **19.72 s** before the three prompts.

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

## What survives local KV cache eviction?

| Status | Test | Result |
|---|---|---|
| 🟢 Storage | [Decode every token](runs/continuous.json) | **4,194,304 / 4,194,304** IDs matched in order |
| 🟢 Replay | [Rebuild local states](docs/method.md#full-run-on-python-source) | **71/71** sampled blocks matched the local run bit for bit |
| 🟢 Lookup | [Find an exact job ID](runs/comparisons/lookups.json) | **32/32** correct · 14 access codes and 18 colors |
| 🟡 Open | Answer across mixed histories | [345/470](docs/public_qa.md#search) complete evidence sets in the top ten. Answer quality remains open. |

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

- [Reproduce full attention at 1.31M](docs/full_reference.md#run-a-checked-build-with-one-command) · Add `--through 1310720` to the 4M command on Apple Silicon.
- [Check the saved results](experiments/test_attention_results.py) · On macOS or Linux with Python 3.11+, run the following from the repo root. No model or GPU required.

```bash
python3 experiments/attention_evidence.py --directory runs/research --through 1310720
PYTHONPATH=experiments python3 -m unittest test_attention_results
```

- [Exact quote lookup](docs/passage_use.md#reproduce-the-scan) · Try the 4M scan or supply your own token cues.
- [8K demo](docs/method.md#reproduce) · Two different access codes leave [identical cached states](runs/distinguish.json). Replay recovers both.
- [4M local-attention benchmark](docs/method.md#continuous-audit-and-restart) · Verify every token, compare states and measure peak memory.

Run the checks with the [pinned environment and base weights](docs/method.md#reproduce). The suite audits the saved measurements and runs short model controls. The linked benchmark commands above regenerate the long runs.

```bash
CHECK_MODEL=1 python -m unittest discover -s experiments -v
```

## License and citation

- [BSD with attribution](LICENSE) · If you redistribute the software, retain the acknowledgment in clause 4 and follow the other license terms.
- Please cite [KV Rebuild](CITATION.cff).

---

**Inspiration** · [@tactical_nook’s 4M test](https://x.com/tactical_nook/status/2135265493003153598) reported 7 MB of active KV. Our independent test counts the archive too. [Separate 100M post](https://x.com/tactical_nook/status/2135278612009947257).
