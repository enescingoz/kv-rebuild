# Attention checks and failure cases

[Benchmarks](benchmarks.md) · [Full run](full_reference.md) · [Audit these tables](../experiments/test_research_results.py)

**A matching prediction can hide a numerical error.** Six of 26 short prompts produced the right token but different scores with an earlier reader. The [updated reader](../experiments/dense_heads.py) preserves the kernel shape for those widths. [All 26 score vectors matched on the rerun](../runs/research/attention-widths.json).

## Queries without the token archive

At **2,097,152 tokens**, we gave the reader only the manifest and packed KV files in a temporary directory. We checked every model projection and head read. Only the new prompt and continuation positions went through the model. All **12/12** predictions, hidden digests and logit digests matched the [two-head reference](../runs/research/audit-2097152.json).

| Test | New positions per layer | Head reads | Packed reads | Decoded KV | Process peak |
|---|---:|---:|---:|---:|---:|
| [No tape at 2,097,152](../runs/research/trace-2097152.json) | 43 | 672 | 541.49 GB | 721.55 GB | [2.71 GB](../runs/research/trace-2097152.time) |

This separate trace took [247.91 s](../runs/research/trace-2097152.time). Totals cover three prompts with four predictions each. Each prediction still read every layer’s KV.

Repeat after the [checked 2M build](full_reference.md#run-a-checked-build-with-one-command).

```bash
CHECK_TRACE_CACHE=results/checked-4m/cache CHECK_TRACE_PREFIX=2097152 \
  PYTHONPATH=experiments python -m unittest test_streamed_reference.DirectTests.test_all_prompts_without_input
```

## What passed at 4M?

Only the **first of 28 layers** has an independent 4M check on this branch. With the direct reader, the 56,832 hidden values for three prompts and three fixed newline steps matched the reference. Reading keys ahead exceeded the 5 GB target.

| After the full 4M input | Peak process | Median prompt | Median newline |
|---|---:|---:|---:|
| [Full-width reference](../runs/research/boundary-reference.json) | 🔴 [7.35 GB](../runs/research/boundary-reference.time) | 0.369 s | 0.075 s |
| [Direct](../runs/research/boundary-direct.json) | 🟢 [4.48 GB](../runs/research/boundary-direct.time) | 1.090 s | 0.290 s |
| [Keys read ahead](../runs/research/boundary-keys.json) | 🔴 [5.33 GB](../runs/research/boundary-keys.time) | 1.822 s | 0.770 s |

The [test](../experiments/query_boundary.py) packed 3,237,457,904 bytes for this layer and requested 19,424,747,424 bytes over six steps. The fixed newline tests a decoding step without asking Qwen to choose a token.

<details>
<summary>Layer 1 projection and negative controls</summary>

| At 4M tokens | Wide projection | Dictionary with repeated buffer updates | Direct gather |
|---|---:|---:|---:|
| Layers tested | 1/28 | 1/28 | 1/28 |
| KV heads matched by digest | Reference | 2/2 | 2/2 |
| Final 512 positions, hidden values matched by digest | Reference | 786,432/786,432 | 786,432/786,432 |
| Peak process footprint | 🔴 [7.39 GB](../runs/overnight/aligned-full.time) | [6.49 GB](../runs/overnight/aligned-dictionary.time) | 🟢 [3.60 GB](../runs/overnight/aligned-gather.time) |
| KV materialization | 4.47 s | 11.14 s | 0.33 s |
| Final 512-row forward with prepared KV | 2.53 s | 2.04 s | 2.11 s |
| Total including verification hashes | [8.85 s](../runs/overnight/aligned-full.json) | [15.57 s](../runs/overnight/aligned-dictionary.json) | [4.96 s](../runs/overnight/aligned-gather.json) |

- [Full projection](../runs/overnight/aligned-full.json) and [dictionary lookup](../runs/overnight/aligned-gather.json) used the same 512-row alignment. Reusing projections by token ID [fails in deeper layers](../runs/overnight/shared-values.json).
- A [separate two-head test](../runs/research/stream-boundary.json) peaked at [4.76 GB](../runs/research/stream-boundary.time). Removing the causal mask in a [synthetic check](../runs/research/mix-4194304.json) changed 24 values.

</details>

## Does the longer history help?

We gave Qwen the same three 512-token Python blocks after different prefixes. At each step it saw the real previous tokens. The model predicted fewer next tokens correctly as the history grew, even when its states matched the reference. [Raw scores](../runs/research/quality-786432.json)

| Prior tokens | Correct out of 1,533 | Accuracy | Mean loss in nats |
|---|---:|---:|---:|
| Fresh block | 1,183 | 77.17% | 0.999 |
| 131,072 | 1,094 | 71.36% | 1.296 |
| 262,144 | 134 | 8.74% | 6.330 |
| 393,216 | 101 | 6.59% | 6.418 |
| 524,288 | 82 | 5.35% | 7.208 |
| 655,360 | 72 | 4.70% | 8.044 |
| 786,432 | 69 | 4.50% | 7.971 |

<details>
<summary>Original blocks and the independent CPU check</summary>

**Position or history?** In a [separate control](../runs/research/offset-control.json), moving 32 isolated blocks from position zero to a 4M offset changed accuracy from 66.56% to 66.33%. Giving Qwen the actual history cut accuracy on the last 16 blocks from 68.46% to 28.91%.

Each row below compares the same final block with and without the preceding history. The blocks differ between rows.

| Block ending at | Same block alone | With preceding history |
|---|---:|---:|
| 131,072 | 311/511 | 327/511 |
| 262,144 | 397/511 | 57/511 |
| 393,216 | 336/511 | 36/511 |
| 524,288 | 279/511 | 35/511 |
| 655,360 | 380/511 | 23/511 |
| 786,432 | 368/511 | 24/511 |

The [CPU scorer](../experiments/reference_quality.py) also checked [all 262,143 adjacent targets](../runs/research/cpu-reference-262144.json) from the [full-width run](../runs/research/audit-262144.json). At the 257 comparison points, 257/257 top choices, 41/257 normalized hidden digests and 0/257 complete logit vectors matched the GPU. This check measures accuracy. For bitwise agreement, use the GPU reference.

| First prediction offset | Correct / targets | Accuracy | Mean loss in nats |
|---:|---:|---:|---:|
| 0 | 26,465/32,768 | 80.76% | 0.831 |
| 32,768 | 25,477/32,768 | 77.75% | 0.956 |
| 65,536 | 25,333/32,768 | 77.31% | 0.966 |
| 98,304 | 23,077/32,768 | 70.43% | 1.299 |
| 131,072 | 22,044/32,768 | 67.27% | 1.544 |
| 163,840 | 11,807/32,768 | 36.03% | 3.414 |
| 196,608 | 4,198/32,768 | 12.81% | 5.500 |
| 229,376 | 3,483/32,767 | 10.63% | 6.261 |

</details>

## What did the reader cost?

Medians across three individual requests per prefix on one M5 MacBook Air. Open time covers validation. “First” and “Four” start after setup. RAM is the peak process footprint. The readers below used different layouts and file access settings.

<details>
<summary>Up to 131,072 tokens · direct reads versus copying</summary>

These [copy](../runs/research/copy-single.json) and [direct](../runs/research/direct-single.json) runs used uncompressed BF16 KV and resident weights.

| Prefix | Copy, first prediction | Direct, first prediction | Copy, four predictions | Direct, four predictions |
|---:|---:|---:|---:|---:|
| 8,192 | 0.105 s | 0.100 s | 0.341 s | 0.320 s |
| 32,768 | 0.344 s | 0.264 s | 0.981 s | 0.647 s |
| 65,536 | 0.634 s | 0.569 s | 1.779 s | 1.188 s |
| 98,304 | 0.958 s | 0.713 s | 2.648 s | 1.614 s |
| 130,560 | 1.178 s | **0.971 s** | 3.582 s | **2.026 s** |

</details>

<details>
<summary>262,144 tokens · three prompts and four storage passes</summary>

| Reader | First prediction | Four predictions | File bytes per query | Peak process |
|---|---:|---:|---:|---:|
| [Direct, staged weights](../runs/research/probe-262144-after.json) | 2.85 s | 8.32 s | 22.56 GB | [1.39 GB](../runs/research/probe-262144-after.time) |
| [Two workers, resident weights](../runs/research/fast-262144.json) | **1.82 s** | **3.89 s** | 22.56 GB | [3.62 GB](../runs/research/fast-262144.time) |
| [Four workers, mapped files and resident weights](../runs/research/mapped-262144.json) | **1.61 s** | **2.95 s** | 22.56 GB | [3.65 GB](../runs/research/mapped-262144.time) |
| [Sparse draft, staged weights](../runs/research/draft-262144.json) | 3.56 s | 8.27 s | 23.27 GB | [1.24 GB](../runs/research/draft-262144.time) |

After the first prediction, two workers reached 1.44 tokens/s and mapped reads reached 2.20 tokens/s. The draft accepted 0/9 proposed tokens. The [full-width verifier](../runs/research/audit-262144.json) computed the prefix from zero.

| Median over four passes | [Two-worker run](../runs/research/bandwidth-262144.json) | [Four-worker run](../runs/research/bandwidth-mapped.json) |
|---|---:|---:|
| Read only | 0.619 s | 0.535 s |
| Read only, macOS no-cache hint | 0.713 s | 0.692 s |
| Read and unpack sequentially | 1.968 s | 1.632 s |
| Read and unpack concurrently | 1.353 s | **0.554 s** |
| K and V verified in both decoding modes | 28/28 layers | 28/28 layers |
| Peak process | [164 MB](../runs/research/bandwidth-262144.time) | [157 MB](../runs/research/bandwidth-mapped.time) |

</details>

<details>
<summary>524,288 and 786,432 tokens · disk use and read-ahead</summary>

The [524,288-token append](../runs/research/seg-524288.json) peaked at [1.38 GB](../runs/research/seg-524288.time). It packed 15,032,385,536 bytes into 11,281,098,628 bytes plus a manifest of 70,818 bytes.

| Reader and weights | Open | First | Four | Later tokens/s | Peak process |
|---|---:|---:|---:|---:|---:|
| [Split heads, staged](../runs/research/probe-524288-after.json) | 7.59 s | 7.09 s | 21.42 s | 0.21 | [1.58 GB](../runs/research/probe-524288-after.time) |
| [Full width, staged](../runs/research/wide-524288.json) | 7.53 s | 6.17 s | 20.62 s | 0.21 | [1.32 GB](../runs/research/wide-524288.time) |
| [Two workers, staged](../runs/research/parallel-524288.json) | 6.33 s | 6.55 s | 18.16 s | 0.25 | [1.58 GB](../runs/research/parallel-524288.time) |
| [Two workers, resident](../runs/research/fast-524288.json) | 10.85 s | 6.70 s | 19.14 s | 0.23 | [3.82 GB](../runs/research/fast-524288.time) |
| [Mapped, resident](../runs/research/mapped-524288.json) | 9.34 s | 16.26 s | 56.47 s | 0.08 | [3.83 GB](../runs/research/mapped-524288.time) |
| [No-cache hint, staged](../runs/research/stream-524288.json) | 7.55 s | 5.92 s | 17.36 s | 0.26 | [1.46 GB](../runs/research/stream-524288.time) |
| [No-cache hint, resident](../runs/research/stream-resident-524288.json) | 8.04 s | 6.05 s | 15.27 s | 0.33 | [3.86 GB](../runs/research/stream-resident-524288.time) |

With read-ahead enabled, a second buffer holds the next head.

| Reader and weights | Open | First | Four | Later tokens/s | Peak process |
|---|---:|---:|---:|---:|---:|
| [Next head, staged](../runs/research/prefetch-524288.json) | 6.58 s | 3.30 s | 9.05 s | 0.52 | [1.68 GB](../runs/research/prefetch-524288.time) |
| [Next head, resident](../runs/research/prefetch-resident-524288.json) | 7.11 s | 3.31 s | 9.63 s | 0.49 | [4.11 GB](../runs/research/prefetch-resident-524288.time) |

- **Projection** · Staged read-ahead processed **5.88 GB/s** including computation. A 4M scan at the same packing ratio would take **90.25 GB** of logical reads. One token per second would require **15.34×** that rate.
- **Measured at 786,432** · The [direct reader](../runs/research/probe-786432-after.json) took 7.41 s for the first prediction and 19.95 s for four, with 67,686,178,896 packed bytes requested per prompt.

</details>

<details>
<summary>Can we check a completed prefix while the build continues?</summary>

The [disk check](../experiments/sealed_readback.py) read nine completed segments and excluded the in-progress segment. It checked cumulative keys and values for all 28 layers at every boundary. It did no model inference.

| Prefix | Packed | Decoded | Digests matched | Wall time | Process peak |
|---|---:|---:|---:|---:|---:|
| [Sealed 1,179,648](../runs/research/readback-1179648.json) | 25.38 GB | 33.82 GB | 504/504 | [114.69 s](../runs/research/readback-1179648.time) | 0.33 GB |

</details>

[Original protocols by experiment](https://github.com/enescingoz/kv-rebuild/tree/153b7a2621dc85942a43f899873cfa6dafefa942/docs) · [Saved results](../runs/research/)
