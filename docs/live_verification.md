# Live KV retrieval at 2M

Qwen checks each proposed continuation against the full history. As it checks, it [selects rows](dynamic_kv.md#refreshing-historical-rows-while-generating) for the next draft using the latest committed token. Can we fit those updates under 5 GB?

## First prediction and continued generation

All trials below use the [same verified prefix](full_reference.md) and [32-position code check](../runs/dynamic/reference-2097152.json). The first prediction includes opening the archive, setting up Qwen and processing the prompt.

| Draft selector | First prediction | Peak RAM | Full passes | KV read per prediction | Tokens/s after first |
|---|---:|---:|---:|---:|---:|
| [Original, 20 nodes](../runs/dynamic/live-2097152.json) | 26.72 s | 6.08 GB | 4 | 5.64 GB | 0.751 |
| [Batched, 20 nodes](../runs/dynamic/rank-wide-2097152.json) | 23.70 s | 6.08 GB | 4 | 5.64 GB | 0.682 |
| [Batched, smaller sample, 16 nodes](../runs/dynamic/rank-2097152.json) | 18.26 s | 4.86 GB | 6 | 8.46 GB | 0.450 |

- **Startup** · [Two Metal kernels](../experiments/priority_rank.py) rank historical rows for the draft in batches of 48 queries. They compute each query's normalizer, then sum its probabilities directly into the row scores. This avoids allocating an entire FP32 probability matrix.
- **Tradeoff** · The smaller sample kept 65,536 rows per head in layers 1–7 and 32,768 in layers 8–27. Layer 0 uses a checked table of token projections. Smaller samples and narrower trees saved RAM. On this prompt they required two extra scans.
- **Verification** · The selector is approximate. Reordering FP32 additions can even change which rows enter the draft. The full verifier still checked all positions in the 45.12 GB packed prefix. The smaller sample used 95,695 additional live selections, counting repeats across rounds, layers and heads.
- **Timing** · Each entry is a separate run on an M5 MacBook Air. Speed includes proposals, rejected branches and reading the cache. Disk reads are logical bytes. Process peak excludes the OS file cache. The timings vary with system load.

## What matched?

- **2M** · The smaller sample matched **160/160 greedy IDs** and every BF16 hidden-state and logit digest. The [four additional prompts](../runs/dynamic/rank-boundary-2097152.json) took 4–8 full passes each. Peak process memory reached **4.88 GB** and generation speed ranged from 0.272 to 0.635 tokens/s, with a median of **0.399**.
- **Short controls** · All 32 IDs and logit digests matched the stock decoder at both [65,536](../runs/dynamic/rank-65536.json) and [130,560](../runs/dynamic/rank-130560.json) positions.
- **What a user would see** · The first stop tokens appeared at positions 7, 9, 1, 14 and 2. The third prompt would give an empty answer. We kept decoding to check the arithmetic. Qwen2.5-1.5B is configured for 131,072 positions. Matching the extrapolated decoder leaves both answer quality and interactive speed open.

## Reproduce

Use the [checked 2M cache](full_reference.md#run-a-checked-build-with-one-command). If building from scratch, stop at 2,097,152. Run each command separately in the project environment with a fresh output directory.

```bash
cache=results/checked-4m/cache
out=results/dynamic/rank
python experiments/priority_trial.py "$cache" 2097152 "$out/code.json" --fused-rank 32768 --refresh-band 4096 --width 16 --fan 2 --temperature 0.1
python experiments/priority_trial.py "$cache" 2097152 "$out/four.json" --fused-rank 32768 --refresh-band 4096 --width 16 --fan 2 --temperature 0.1 --boundary
python experiments/priority_trial.py "$cache" 2097152 "$out/wide.json" --fused-rank 65536 --refresh-band 4096 --width 20 --fan 2 --temperature 0.1
PYTHONPATH=experiments python -m unittest test_priority_results
```

The [saved-report audit](../experiments/test_priority_results.py) works without MLX. On the tested Metal backend, run `PYTHONPATH=experiments python -m unittest test_priority_rank test_live_kv` to compare the kernels with the baseline and check that only the committed query selects live rows.

## Verifying layer zero from the token table

The first layer is unusual. Before rotary position encoding, two occurrences of the same token have identical keys and values. That lets us replace **one layer's disk reads** with a table of 21,161 distinct projections, an index for each input position and the rotary scale.

| First layer at 2,097,152 positions | Size |
|---|---:|
| Unpacked BF16 keys and values | 2.15 GB |
| Packed keys and values in the original archive | 1.62 GB |
| Checked projection table and position indices | **30.06 MB** |

1. **Check once per prompt.** Reconstruct both heads at every absolute position. Compare all **1,073,741,824 BF16 words** with the archived layer before emitting a prediction.
2. **Reuse exact work.** Within a round, reuse the draft’s first-layer attention only when every query and causal suffix byte matches. For any other node, evaluate the full history from the [checked table](../experiments/dictionary_attention.py).
3. **Read the other 27 layers.** Their keys depend on prior context. Each verification round still reads 43.51 GB of packed KV. The full 45.12 GB archive stays on disk. A smaller read volume does not guarantee a lower time per token.

[The 2M code run](../runs/dynamic/table-2097152.json) reused 58 of 67 first-layer attention outputs across five verification rounds. This saved **8.09 GB of logical reads**, from 270.74 GB to 262.65 GB for 32 predictions. The two runs produced identical trees, live selections, token IDs, hidden states and logits. Throughput barely changed at **0.449 vs 0.450 tokens/s**. Process peak was **4.84 GB**.

[65K](../runs/dynamic/table-65536.json) and [130K](../runs/dynamic/table-130560.json) controls also matched their earlier trees and predictions. To repeat the comparison add `--verify-table` to the smaller-sample command above and choose a fresh output filename.

The [tests](../experiments/test_segment_verify.py) change the query, suffix keys, values and length independently, invalidate a checked head and exercise a tree with no draft. Cached work expires after one verification round.

## A longer check on four prompts

One prompt extends the old code control. Three new prompts ask for a function, a filename and a number sequence. Each uses the same checked 2M prefix and a fresh suffix.

| Prompt | Matched | First token | Verified tokens/s | Longest pause | Decode rounds | First stop |
|---|---:|---:|---:|---:|---:|---:|
| Code anchor | 64/64 | 19.55 s | 0.422 | 17.71 s | 9 | 7 |
| Clamp function | 64/64 | 16.63 s | 0.345 | 17.13 s | 11 | 3 |
| Copy a filename | 64/64 | 17.15 s | 0.378 | 17.42 s | 10 | 9 |
| Continue a sequence | 64/64 | 16.65 s | 0.338 | 18.16 s | 11 | 7 |

- **6.14 GB peak** · Setup took 2.37 s once. The first-token times start after setup. The three new prompts reached a median of **0.345 verified tokens/s** after that first prediction.
- **7.67 GB per prediction** · Logical disk reads include prompt processing. Each of the 41 decode rounds checked all positions, with layer zero computed from the table.
- **Independent checks** · The [stock decoder](../experiments/continuation_reference.py) read both KV heads and evaluated each prompt separately. Its results for the first 32 code positions matched the earlier independent control. It shared disk reads across prompts, so its timing is excluded from the single-request speed table.
- **Blind comparison** · The verifier ran each prompt from scratch. It opened the [reference scores](../runs/dynamic/extended-2097152.json) after completing all four continuations. Compare the [trees, live selections, timings and released scores](../runs/dynamic/table-extended-2097152.json).
- **User experience** · A normal application would stop at the first end-of-text token. These 64-position tests continue through that token to catch numerical differences. None of the three new completions answered the prompt. The filename prompt requested `willow-472.tar`. Both decoders produced `5 to (i`, a blank line and `The.` before stopping.

Run the control and the verifier separately. Use a fresh output directory.

```bash
cache=results/checked-4m/cache
out=results/dynamic/long
python experiments/continuation_reference.py "$cache" "$out/stock.json" --extended
python experiments/priority_trial.py "$cache" 2097152 "$out/table.json" --extended --control "$out/stock.json" \
  --verify-table --fused-rank 65536 --refresh-band 16384 --width 16 --fan 2 --temperature 0.1
```
