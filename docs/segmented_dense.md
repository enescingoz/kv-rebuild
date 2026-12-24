# Building a dense cache in segments

**Can a dense cache grow beyond RAM without discarding old tokens?** We tested an appendable cache for Qwen2.5-1.5B BF16 on an M5 MacBook Air. Every layer attends to the entire preceding prefix. Each new prediction still reads the historical keys and values from disk.

[Benchmarks](benchmarks.md) · [Storage format](packed_attention.md) · [Reproduce](#reproduce)

## What did we compare?

| Scope | Check | Result | Peak process |
|---|---|---|---:|
| [2,048 tokens in two segments](../runs/research/segment-smoke.json) | [Stock MLX-LM](../runs/research/segment-reference.json) | All 28 KV layers and four hidden blocks matched | [1.10 GB](../runs/research/segment-smoke.time) |
| [Reopen, two heads](../runs/research/probe-smoke-wide.json) | Three prompts after 1,536 tokens | 12/12 predictions and score fingerprints matched stock | [1.12 GB](../runs/research/probe-smoke-wide.time) |
| [Reopen, one head at a time](../runs/research/probe-smoke.json) | Same prompts | 12/12 predictions and score fingerprints matched stock | [1.14 GB](../runs/research/probe-smoke.time) |
| [131,072-token build](../runs/research/seg-131072.json) | [Stock MLX-LM](../runs/overnight/native-reference.json) | 28/28 KV layers and 256/256 prefill block checks matched | [1.27 GB](../runs/research/seg-131072.time) |
| [131,072-token batch](../runs/research/seg-131072-query.json) | 15 prompts across five prefixes | 60/60 predictions and all 9,116,160 logit values matched by digest | [0.90 GB](../runs/research/seg-131072-query.time) |
| [131,072-token full-width check](../runs/research/seg-131072-wide.json) | Last 512 rows and three prompts at 130,560 | Same final hidden block, 12/12 predictions and all score fingerprints matched stock | [1.25 GB](../runs/research/seg-131072-wide.time) |
| [4,194,304 tokens, first layer only](../runs/research/packed-boundary.json) | [Full-width first layer](../runs/overnight/aligned-full.json) | Both KV tensors and the last 786,432 hidden values matched by digest | [3.20 GB](../runs/research/packed-boundary.time) |

**131,072 tokens.** The build took 329.71 seconds wall time. It wrote 2,820,353,212 bytes of KV plus an 18,152-byte manifest. Both readers opened those same files. The batch took 14.99 seconds after opening and generated four tokens per prompt. Peak memory is per process. Disk storage, the OS file cache and other processes are separate.

The [4M boundary test](../experiments/packed_boundary.py) regenerated the first layer's KV from the input IDs using a [projection table](first_layer.md). It checked all 4,194,304 IDs, decoded the saved prefix and computed the final 512 rows. This layer occupied **3.24 GB** packed versus **4.29 GB** raw. Later layers depend on the preceding attention outputs. A table of token IDs cannot supply those layers.

## How does it work?

1. [Build](../experiments/segmented_dense.py) a token archive. Decode and compare every ID in order. A partial export reports only the length actually processed through the model.
2. Keep one segment of hidden states in memory. For each layer, load one historical KV head at a time, append 512 rows per step and keep absolute rotary positions. Combine both groups of attention outputs before applying the residual and MLP.
3. Write and verify the new [packed KV files](../experiments/packed_archive.py). A checkpoint records completed layers and the hidden states needed to resume. The builder validates hashes on restart.
4. [Reopen](../experiments/packed_probe.py) in a new process. Replay the final 512 input positions as a control, then replace those positions with fixed prompts. The query path reads saved KV and processes only the new prompt and generated tokens.

The configured limit is **131,072 positions**. Above it we explicitly extrapolate absolute positions with the original RoPE base of 1,000,000, no scaling, no sliding window and no weight changes. Comparing two readers of the same extended cache checks consistency. Independent verification requires a separate construction of the prefix.

## How do we account for restarts?

- Keep the macOS `/usr/bin/time -l` output for every process. The highest peak among all successful stages is the build peak when the stages run one at a time.
- New macOS builds also record `process_peak_through_checkpoint` on each saved layer. This is the process lifetime peak in bytes from [Darwin's resource counter](../experiments/footprint.py) at the time of that save. Earlier checkpoints keep their readings after a restart.
- An interrupted command can leave an empty time report. A checkpoint covers work up to that save. If later work has no measurement, repeat the affected stages before reporting a complete build peak. The separate MLX allocator counter excludes other process memory.

## Reproduce

Use the [pinned environment](method.md#reproduce) and a C11 compiler. Results contain timings and tensor fingerprints. Keep the input archive, model and KV files private.

```bash
mkdir -p results
python experiments/dense_reference.py --tokens 2048 --steps 4 --out results/segment-reference.json
python experiments/segmented_dense.py --native results/segment-reference.json \
  --tokens 2048 --segment 1024 --directory results/segment-smoke --resume --out results/segment-smoke.json
for mode in split wide; do
  extra=()
  if [ "$mode" = wide ]; then extra=(--wide); fi
  python experiments/packed_probe.py --directory results/segment-smoke \
    --build results/segment-smoke.json --reference results/segment-reference.json \
    "${extra[@]}" --out "results/probe-$mode.json"
done
/usr/bin/time -l -o results/packed-boundary.time python experiments/packed_boundary.py \
  --control runs/overnight/aligned-full.json --out results/packed-boundary.json
```

### Grow the prefix

The following command prepares the 4M input and stops after the first 131,072 positions. It leaves a 24 GB free-space reserve. Use a new output file on each successful extension. If interrupted, repeat the same command with the same directory.

```bash
through=131072
ref=runs/overnight/native-reference.json
/usr/bin/time -l -o "results/seg-$through.time" python experiments/segmented_dense.py \
  --native "$ref" --tokens 4194304 --through "$through" --extrapolate \
  --checkpoint-layers 4 --reserve-gb 24 --directory results/long --resume \
  --out "results/seg-$through.json"
python experiments/dense_batch.py --reference "$ref" --directory results/long \
  --split-heads --direct --packed --out results/seg-131072-query.json
python experiments/packed_probe.py --build results/seg-131072.json --directory results/long \
  --reference "$ref" --wide --out results/seg-131072-wide.json
```

For a longer run, change `through` in increments of 131,072 and repeat only the build command. Check each exported prefix before extending it. Extensions replace the active manifest. Storage grows with length and prefill attention work grows quadratically. A complete packed build could take days and roughly **90 GB on disk** at the short-run compression ratio.
