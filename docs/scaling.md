# Querying 524,288 tokens with full attention

**The fastest run reached the first prediction in a median 3.30 s and four predictions in 9.05 s.** It used 11.28 GB of KV files. We still missed our warm single-query target of under 2 s to start and at least one more token per second.

[Benchmarks](benchmarks.md) · [Independent check at 262,144](extended_cache.md#independent-check) · [Reproduce](#reproduce)

## What matched?

- **Input** · We recovered the first 524,288 token IDs from the 4,194,304-token Python archive and ran all 28 layers over those 524,288 positions. Qwen2.5-1.5B BF16 on an M5 MacBook Air, 512 rows per call, no retraining.
- **Position settings** · Full causal attention, RoPE base 1,000,000, no scaling or sliding window. Positions beyond 131,072 extrapolate past Qwen’s configuration.
- **Prefill** · The final 512-row block at each of four segment boundaries matched the [separate million-token run](../runs/overnight/million-build.json) by hidden-state and logit digest.
- **Queries** · We appended three different prompts after position 524,288 and generated four greedy predictions each. All readers agreed on **12/12 token IDs** and the digests of **1,823,232 logits** and **66,048 hidden values**.
- **Scope** · The readers shared the same historical KV files. The [later decoder check](full_reference.md#predictions-after-each-verified-prefix) also verified all 12 predictions against the independently computed million-token history. Neither test measures answer quality.

## What did it cost?

| Build | Result |
|---|---:|
| [Append from 262,144 to 524,288](../runs/research/seg-524288.json) | 59 min 38 s |
| [Peak process during append](../runs/research/seg-524288.time) | 1.38 GB |
| Total of the [three successful build commands](extended_cache.md#what-fits-in-ram) | 1 h 20 min 35 s |
| Raw BF16 tensors | 15,032,385,536 bytes |
| Packed KV files | 11,281,098,628 bytes |
| Manifest | 70,818 bytes |

Each row below reports query medians across the same three prompts. Opening includes integrity checks. We also verified the last prefill block before timing the prompts. The rate covers the last three predictions. Each process peak includes setup. macOS accounts for the process separately from the system file cache.

| Reader and weights | Open | First | Four | Later tokens/s | Peak process |
|---|---:|---:|---:|---:|---:|
| [Split heads, staged](../runs/research/probe-524288-after.json) | 7.59 s | 7.09 s | 21.42 s | 0.21 | [1.58 GB](../runs/research/probe-524288-after.time) |
| [Full width, staged](../runs/research/wide-524288.json) | 7.53 s | 6.17 s | 20.62 s | 0.21 | [1.32 GB](../runs/research/wide-524288.time) |
| [Two workers, staged](../runs/research/parallel-524288.json) | 6.33 s | 6.55 s | 18.16 s | 0.25 | [1.58 GB](../runs/research/parallel-524288.time) |
| [Two workers, resident](../runs/research/fast-524288.json) | 10.85 s | 6.70 s | 19.14 s | 0.23 | [3.82 GB](../runs/research/fast-524288.time) |
| [Mapped, resident](../runs/research/mapped-524288.json) | 9.34 s | 16.26 s | 56.47 s | 0.08 | [3.83 GB](../runs/research/mapped-524288.time) |
| [No-cache hint, staged](../runs/research/stream-524288.json) | 7.55 s | 5.92 s | 17.36 s | 0.26 | [1.46 GB](../runs/research/stream-524288.time) |
| [No-cache hint, resident](../runs/research/stream-resident-524288.json) | 8.04 s | 6.05 s | 15.27 s | 0.33 | [3.86 GB](../runs/research/stream-resident-524288.time) |

### Reading ahead

A later [read-ahead test](../experiments/prefetch_head.py) used the same files, no-cache hint, prompts and timing boundaries. While the GPU processes one head, the CPU loads and unpacks the next head into separate buffers. Each GPU read finishes before its buffers can be reused.

| Reader and weights | Open | First | Four | Later tokens/s | Peak process |
|---|---:|---:|---:|---:|---:|
| [Next head, staged](../runs/research/prefetch-524288.json) | 6.58 s | 3.30 s | 9.05 s | 0.52 | [1.68 GB](../runs/research/prefetch-524288.time) |
| [Next head, resident](../runs/research/prefetch-resident-524288.json) | 7.11 s | 3.31 s | 9.63 s | 0.49 | [4.11 GB](../runs/research/prefetch-resident-524288.time) |

- **Buffer size** · Reading the next full head while processing the current one holds two K and two V buffers. The optional `--prefetch-keys` mode rotates two K buffers and reuses one V buffer after the GPU finishes. At 4M tokens the three buffers alone would occupy about 3.22 GB. This is a shape calculation before weights and runtime overhead.
- **Comparability** · Available RAM and background load changed between runs. These observations alone cannot isolate the effect of reading ahead.
- **Why latency matters** · Each query skipped full-history model replay but still read **45.12 GB** of packed data across four steps. These are logical bytes. OS caching can change physical disk traffic.
- **Reader choice** · Mapping was fastest [at 262,144](extended_cache.md#query-latency) and slowest here. Four workers using the macOS `F_NOCACHE` hint gave the lowest medians in the initial comparison. We use staged weights for longer runs to leave room for attention buffers.

### How far is one token per second at 4M?

The staged read-ahead run processed **5.88 GB/s** of logical KV during generation. We divided the 11,281,098,628 packed bytes per pass by the median time per prediction after the first. This rate includes the model computation and unpacking.

At the same bytes per position, a 4,194,304-token pass would read **90.25 GB**. With one full pass per prediction, one token per second would require **15.34×** the observed end-to-end rate. This is a budget estimate for this reader. Physical SSD traffic depends on caching. We have yet to time all 28 layers at 4M.

## Extending to 786,432

- [All 28 layers](../runs/research/seg-786432.json) reached 786,432 input tokens. The final 512-row block matched the earlier million-token run at all **six** segment boundaries. Packed KV occupied **16,921,544,724 bytes**, compared with 22,548,578,304 bytes raw.
- The [direct query run](../runs/research/probe-786432-after.json) checked the final 512-row block again before appending each of the three questions independently. The median was **7.41 s** to first prediction and **19.95 s** for four, with [1.94 GB peak process memory](../runs/research/probe-786432-after.time). Each prompt requested 67,686,178,896 packed bytes including the three subsequent predictions. The [independent check](full_reference.md#predictions-after-each-verified-prefix) subsequently verified all twelve predictions and the associated hidden and logit fingerprints. A separate [prediction quality check](position_quality.md) found only 4.50% next-token accuracy on three held-out blocks appended at this length.
- The [resumed process](../runs/research/seg-786432.time) peaked at **1.50 GB**. It started after 655,360 complete positions plus four layers of the next segment. The interruption left the preceding process without a final peak measurement. We report the resumed process separately.

## Extending to 917,504

- The [seventh checkpoint](../runs/research/seg-917504.json) covers all **28 layers**. The final 512 rows at each of seven boundaries matched the hidden-state and vocabulary digests of the earlier million-token run.
- We reopened the completed segments and exported the manifest separately while the build continued. The export has no end-to-end build timing. The [independent readback](attention_checks.md#what-survives-a-full-disk-read) checks the stored bytes. A separate decoder still has to verify subsequent predictions.

## Reproduce

[Finish the 262,144-token experiment](extended_cache.md#reproduce) before extending its directory. Use fresh output filenames. Run in Bash on macOS.

```bash
dir=results/long
build=results/seg-524288.json
probe=results/probe-524288-after.json
/usr/bin/time -lo results/seg-524288.time python experiments/segmented_dense.py \
  --native runs/overnight/native-reference.json --tokens 4194304 --through 524288 \
  --extrapolate --checkpoint-layers 4 --reserve-gb 24 --directory "$dir" --resume --out "$build"
run_probe() {
  local name=$1
  shift
  /usr/bin/time -lo "results/$name.time" python experiments/packed_probe.py \
    --directory "$dir" --build "$build" --after --extrapolate --out "results/$name.json" "$@"
}
run_probe probe-524288-after
run_probe wide-524288 --wide --reference "$probe"
run_probe mapped-524288 --mapped --resident --reference "$probe"
run_probe parallel-524288 --parallel --reference "$probe"
run_probe fast-524288 --parallel --resident --reference "$probe"
run_probe stream-524288 --uncached --reference "$probe"
run_probe stream-resident-524288 --uncached --resident --reference "$probe"
run_probe prefetch-524288 --uncached --prefetch --reference "$probe"
run_probe prefetch-resident-524288 --uncached --resident --prefetch --reference "$probe"

# Optional paired timing. Reverse the prompt and reader order on the second pass.
python experiments/paired_decode.py --directory "$dir" --build "$build" \
  --reference "$probe" --extrapolate --out results/paired-524288.json

# Extend only after all the comparisons at the current length.
/usr/bin/time -lo results/seg-786432.time python experiments/segmented_dense.py \
  --native runs/overnight/native-reference.json --tokens 4194304 --through 786432 \
  --extrapolate --checkpoint-layers 4 --reserve-gb 24 --directory "$dir" --resume \
  --out results/seg-786432.json
build=results/seg-786432.json
run_probe probe-786432-after --uncached

# Check the files at this length before resuming. Then append the seventh segment.
python experiments/segmented_dense.py --native runs/overnight/native-reference.json \
  --tokens 4194304 --through 917504 --extrapolate --checkpoint-layers 1 \
  --reserve-gb 24 --directory "$dir" --resume --out results/seg-917504.json
```
