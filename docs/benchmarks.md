# KV Rebuild benchmarks

[Full attention](#full-attention) · [Local replay](#local-replay) · [Conversation memory](#reliable-long-term-memory-goal-1) · [Audit the numbers](#check-the-numbers)

**Two experiments, two ways to save RAM.** Both used Qwen2.5-1.5B BF16 on an M5 MacBook Air.

| Question | Full attention · 2,097,152 tokens | Local attention · 4,194,304 tokens |
|---|---|---|
| What stays available? | Every layer’s keys and values on disk | All input IDs and up to 92 active KV positions |
| What did the process peak at? | [2.48 GB](../runs/research/probe-2097152-after.time) during inference | [3.44 GB](../runs/continuous.time) during the stream and checks |
| What did we store? | 45.12 GB of packed KV on disk, plus the input archive | 2.93 MB token archive plus 2.64 MB of active KV |
| How long did it take? | [27.65 s](../runs/research/probe-2097152-after.json) to the first prediction | [552 ms](replay.md) to answer an exact-ID lookup on a separate test archive |

Timings are warm medians for different tasks. Memory uses decimal units and the macOS peak process footprint. The filesystem cache and disk storage are separate.

## Full attention

| Test | Comparison | Result |
|---|---|---|
| [2,097,152 tokens](full_reference.md#dense-extensions-beyond-the-1m-anchor) | Recomputed 262,144 positions after 1,835,008 verified tokens | [56/56 K/V digests, 262,144/262,144 final rows and 12/12 predictions matched](../runs/research/attention-2097152.json) |
| [1,835,008 tokens](full_reference.md#dense-extensions-beyond-the-1m-anchor) | Recomputed 262,144 positions after 1,572,864 verified tokens | [56/56 K/V digests, 262,144/262,144 final rows and 12/12 predictions matched](../runs/research/attention-1835008.json) |
| [1,572,864 tokens](full_reference.md#dense-extensions-beyond-the-1m-anchor) | Recomputed 262,144 positions after 1,310,720 verified tokens | [56/56 K/V digests, 262,144/262,144 final rows and 12/12 predictions matched](../runs/research/attention-1572864.json) |
| [1,310,720 tokens](full_reference.md#dense-extensions-beyond-the-1m-anchor) | Recomputed 262,144 positions after 1,048,576 verified tokens | [56/56 K/V digests, 262,144/262,144 final rows and 12/12 predictions matched](../runs/research/attention-1310720.json) |
| [1,048,576 tokens](full_reference.md#two-independent-builds-at-1048576-tokens) | Two builds, then three prefix lengths | [36/36 predictions and 5,469,696 logits matched](../runs/research/prefix-audit-1048576.json) |
| [First layer at 4M](attention_checks.md#what-passed-at-4m) | Reuse projections for repeated IDs | [786,432/786,432 final-block hidden values matched](../runs/overnight/aligned-gather.json) in layer 1 only |

Qwen is configured for 131,072 positions. Longer runs extrapolate positions. [Prediction quality dropped sharply](attention_checks.md#does-the-longer-history-help) despite numerical agreement. [Full 4M verification remains open.](status-attention.md)

### Stock Qwen vs KV Rebuild

Both runs used full attention at the configured limit. KV Rebuild ran the build and batch in separate processes. [Repeat this comparison](full_reference.md#repeat-the-stock-comparison)

| Measurement | [Stock Qwen](../runs/overnight/native-reference.json) | KV Rebuild |
|---|---:|---:|
| Input tokens | 131,072 | 131,072 |
| Peak process memory, reference / staged build | 🔴 [7.63 GB](../runs/overnight/native-reference.time) | 🟢 [1.27 GB](../runs/research/seg-131072.time) |
| Peak process memory, separate query batch | — | 🟢 [0.90 GB](../runs/research/seg-131072-query.time) |
| Dense KV stored on disk | 0 GB | [2.82 GB](../runs/research/seg-131072.json) |
| Layers with matching keys and values | Reference | **28/28** |
| Greedy predictions matched | Reference | [**60/60**](../runs/research/seg-131072-query.json) |
| BF16 logits matched by digest | Reference | **9,116,160/9,116,160** |
| Retraining required | No | No |

<details>
<summary>Earlier full-attention controls · uncompressed KV and six shared requests</summary>

**Four predictions per branch.** Each entry is a median over three prompts, with the KV ready. These measurements use the original uncompressed cache.

| Prefix tokens | [Stock](../runs/overnight/native-reference.json) | [Weights resident](../runs/overnight/native-fork.json) | [One KV head at a time](../runs/overnight/native-single.json) | KV read per disk branch |
|---:|---:|---:|---:|---:|
| 8,192 | 0.204 s | 0.388 s | 1.106 s | 0.94 GB |
| 32,768 | 0.329 s | 1.226 s | 1.593 s | 3.76 GB |
| 65,536 | 0.451 s | 2.415 s | 2.702 s | 7.52 GB |
| 98,304 | 0.632 s | 3.396 s | 3.545 s | 11.27 GB |
| 130,560 | **0.799 s** | 4.964 s | **4.178 s** | 14.97 GB |

**Growing the archive.** Each column is a separate build or append process.

| Measurement | Native build | Extended build | Append to extended build |
|---|---:|---:|---:|
| History after this step | 131,072 | 1,048,576 | 1,179,648 |
| Peak process footprint | [1.27 GB](../runs/overnight/staged-native.time) | [4.94 GB](../runs/overnight/million-build.time) | [3.44 GB](../runs/overnight/million-extension.time) |
| Dense KV files after this step | 3.76 GB | 30.06 GB | 33.82 GB |
| Command wall time including checks | 5.1 min | 4 h 35 min | 78.0 min |

**Reusing the same cache.** Three requests started at 130,560 positions and three at 1,048,064. The 24 prediction records agreed across readers. Times cover all six requests.

| Reader | Peak process | Six requests, total | KV bytes requested |
|---|---:|---:|---:|
| [Buffered, individual](../runs/overnight/million-fork.json) | 🔴 [5.58 GB](../runs/overnight/million-fork.time) | 168.51 s | 405.52 GB |
| [Memory mapped](../runs/overnight/million-mapped.json) | [3.19 GB](../runs/overnight/million-mapped.time) | 578.46 s | 405.52 GB |
| [Short-window draft](../runs/overnight/million-draft.json) | 🔴 [5.33 GB](../runs/overnight/million-draft.time) | 193.61 s | 386.81 GB |
| [Shared batch](../runs/overnight/million-batch.json) | [4.89 GB](../runs/overnight/million-batch.time) | 80.97 s | 120.20 GB |
| [One KV head, individual](../runs/overnight/million-single.json) | [2.14 GB](../runs/overnight/million-single.time) | 112.83 s | 405.52 GB |
| [One KV head, shared batch](../runs/overnight/million-heads.json) | 🟢 [2.07 GB](../runs/overnight/million-heads.time) | **72.06 s** | **120.20 GB** |

[Original runbook](https://github.com/enescingoz/kv-rebuild/blob/153b7a2621dc85942a43f899873cfa6dafefa942/docs/staged_attention.md)

</details>

## Local replay

| Test | Reference | Result |
|---|---|---|
| [4M Python archive](method.md#storage-and-validation) | Retokenized Python source | [4,194,304/4,194,304 IDs matched](../runs/research/inputs-4194304.json) |
| [Model state at 71 blocks](method.md#full-run-on-python-source) | Uninterrupted local run | [71/71 exact](../runs/continuous.json). Short replay matched 0/71 |
| Predict at six known offsets | 32 predictions per offset | [192/192 tokens and 29,171,712/29,171,712 logits matched](../runs/dev/continuous-full.json) |
| [Look up an ID](replay.md) | 14 access codes and 18 colors | [32/32 correct](../runs/comparisons/lookups.json) with both readers |
| [Search and restore a state](semantic_rewind.md) | 64 paraphrased questions | [61/64 correct passages](../runs/overnight/semantic-stream.json). All 976 predictions matched at those hits |

## Reliable long-term memory (Goal 1)

| Test | What we counted | Result |
|---|---|---|
| [Private history](memory_system.md#benchmark-snapshot) | 28,675 imported messages | 8,221,776 dialogue tokens in a 3.04 MB archive. Text and indexes take additional space |
| [LongMemEval-S](status-memory.md) | Correct answers, separate judge | **422/500 (84.4%)** |
| [LoCoMo](status-memory.md) | Correct answers on judged questions with references | **1,106/1,542 (71.7%)** |

The public tests used an external Codex reader and a second judge model on the same subscription. These are reported runs. The repository includes the [evaluation code](../memory/benchmarks/) and [reproduction steps](status-memory.md), with no private histories or per-question judge transcripts.

<details>
<summary>Earlier local reader · search versus answering</summary>

These controls used a different reader and scoring method. They show why successful retrieval alone cannot establish answer accuracy.

| Test | Setup | Result |
|---|---|---|
| Public session retrieval | All required sessions in the top ten | [461/470 within one history, 345/470 across mixed histories](../runs/overnight/public-qa.json) |
| Answer from public evidence | 4-bit Qwen2.5-1.5B-Instruct, five sessions | [110/470 normalized exact answers](../runs/overnight/focused-qa.json) |
| Live conversation branches | 39 questions in one 4M archive | [38/39 had all required evidence in the chosen session](semantic_rewind.md#conversation-control) |

</details>

## Check the numbers

From the repository root, run these checks with Python 3.11+ and the standard library.

```bash
PYTHONPATH=experiments python3 -m unittest test_benchmark_tables test_attention_results test_research_results
```

The tests compare [saved reports](../runs/) with each other and with the tables. To generate new measurements, follow the [full-attention](full_reference.md#run-a-checked-build-with-one-command), [local replay](method.md#reproduce) or [memory](memory_system.md#quick-start) guide.

[Earlier benchmark tables and protocols](https://github.com/enescingoz/kv-rebuild/blob/153b7a2621dc85942a43f899873cfa6dafefa942/docs/benchmarks.md)
