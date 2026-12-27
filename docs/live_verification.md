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
