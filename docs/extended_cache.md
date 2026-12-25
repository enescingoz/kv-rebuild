# Full attention after 262,144 input tokens

**Qwen2.5-1.5B BF16 on an M5 MacBook Air.** The packed cache reached twice the configured context length with the original weights and rotary parameters. This is an extrapolation experiment. It does not establish model quality beyond the configured window.

[Benchmarks](benchmarks.md) · [Segment builder](segmented_dense.md) · [Reference method](full_reference.md) · [1M comparison](full_reference.md#predictions-after-each-verified-prefix) · [Reproduce](#reproduce)

## What fits in RAM?

| Step | Result | Peak process |
|---|---|---:|
| [First 131,072 positions](../runs/research/seg-131072.json) | 329.71 s, all 28 layers matched native MLX-LM | [1.27 GB](../runs/research/seg-131072.time) |
| [Append another 131,072](../runs/research/seg-262144.json) | 927.45 s, final hidden and logit digests matched the [separate million-token build](../runs/overnight/million-build.json) | [1.34 GB](../runs/research/seg-262144.time) |
| [Reopen for three queries](../runs/research/probe-262144-after.json) | All three prompts started **after** 262,144 tokens | [1.39 GB](../runs/research/probe-262144-after.time) |

- **Build time** was 20 min 57 s for both stages. Each stage ran in a separate process. Peak process footprint comes from macOS. It excludes the OS file cache and other processes.
- **Dense KV on disk** occupied 5,640,617,700 bytes, plus a 35,707-byte manifest. Raw tensors would need 7,516,192,768 bytes. The target input tape occupied another 2,930,444 bytes for 4,194,304 IDs. Only the first 262,144 IDs passed through all layers in this test.
- **Settings** were 512 rows per call, two 131,072-position segments, full causal attention, RoPE base 1,000,000, no scaling, no sliding window and no retraining.

## Independent check

**28/28 KV layers. 12/12 greedy predictions. 1,823,232/1,823,232 logit values matched by digest.** We ran the [full-width reference](../runs/research/audit-262144.json) from position zero in a separate process, without the packed cache or a prefix checkpoint. It recomputed every input row and the final block using stock MLX-LM decoder blocks, both KV heads together.

- **Reference cost.** The successful run took 20 min 1 s and [peaked at 1.93 GB](../runs/research/audit-262144.time). An earlier attempt was interrupted on battery power. It did not supply any state to the successful run. The reference uses extra compute and retains one layer at a time. Its footprint differs from an all-layers-in-memory stock run.
- **What matched.** Both full KV fingerprints for each layer, the final 512-row prefill output and its prediction, all 66,048 sampled continuation hidden values, all logit fingerprints and all 12 greedy IDs. The four query paths below produced the same scores on the same prompts.
- **What was independent.** Input text and model weights were shared. The reference computed its own KV from scratch. It checked the proposed greedy sequences [one step at a time](full_reference.md#how-can-we-check-an-entire-prefix). The archived queries did not rerun the prefill.
- **Limit.** This is an extended-context numerical comparison. Matching an extrapolated Qwen prediction does not show that it is a correct answer.

## Query latency

Median of three different prompts. Timings start with the verified archive open, after a separate final-block check. The staged reader loads individual model layers during each query. The direct run spent 3.80 s opening the archive and checking hashes. Each prompt generated four greedy tokens.

| Reader | First prediction | Four predictions | File bytes per query | Peak process |
|---|---:|---:|---:|---:|
| [Direct, staged weights](../runs/research/probe-262144-after.json) | 2.85 s | 8.32 s | 22.56 GB | [1.39 GB](../runs/research/probe-262144-after.time) |
| [Two workers, resident weights](../runs/research/fast-262144.json) | **1.82 s** | **3.89 s** | 22.56 GB | [3.62 GB](../runs/research/fast-262144.time) |
| [Four workers, mapped files and resident weights](../runs/research/mapped-262144.json) | **1.61 s** | **2.95 s** | 22.56 GB | [3.65 GB](../runs/research/mapped-262144.time) |
| [Sparse draft, staged weights](../runs/research/draft-262144.json) | 3.56 s | 8.27 s | 23.27 GB | [1.24 GB](../runs/research/draft-262144.time) |

**Warm latency.** Both resident readers matched all 12 direct predictions and score digests. The two-worker run reached a median **1.44 tokens/s** after the first prediction, the mapped run **2.20 tokens/s**. We measured the last three predictions per prompt. Opening and verification took 4.46 s and 4.48 s respectively. One earlier two-worker attempt stopped under memory pressure and was retried.

**What the comparison shows.** Four predictions were 2.82× faster with the mapped reader than with the staged reader. It keeps model weights loaded, uses more CPU workers and changes how the files are read. Three prompts are a pilot. The timing does not predict sustained generation speed or 4M performance.

**The draft failed to save reads.** The [draft reader](../experiments/packed_draft.py) took the first 8 and last 2,048 historical rows at every layer with their original rotary positions. It proposed three tokens per prompt. The full verifier rejected the first proposal in each case. It discarded the affected state and continued from the correction. All 12 final predictions and all hidden and score digests agreed with direct decoding. None of the nine proposals could be used. Timing differences include shared-machine variation.

## Does agreement mean good predictions?

[The quality check](position_quality.md) compared the original final block with and without the preceding history. At 262,144, the original hidden states and last logit vector matched the full-width reference, yet the model predicted only **57/511** next tokens correctly. Reading those same 512 tokens alone yielded **397/511**.

## What does one cache pass cost?

The [file benchmark](../experiments/packed_bandwidth.py) reads the same 224 files in four rotating orders. It checks decoded tensors against the build separately from timing. Each measured decode includes reading and unpacking, with no model computation. The two runs occurred while another process performed the independent reference calculation.

| Median over four passes | [Two-worker run](../runs/research/bandwidth-262144.json) | [Four-worker run](../runs/research/bandwidth-mapped.json) |
|---|---:|---:|
| Read only | 0.619 s | 0.535 s |
| Read only, macOS no-cache hint | 0.713 s | 0.692 s |
| Read and unpack sequentially | 1.968 s | 1.632 s |
| Read and unpack concurrently | 1.353 s | **0.554 s** |
| K and V verified in both decoding modes | 28/28 layers | 28/28 layers |
| Peak process | [164 MB](../runs/research/bandwidth-262144.time) | [157 MB](../runs/research/bandwidth-mapped.time) |

The [two-worker reader](../experiments/packed_archive.py) loads K and V separately. The four-worker version also splits work by segment. It maps each immutable file privately and writes disjoint output ranges directly in MLX-compatible buffers. Never modify cache files while reading them. A mapped file can be served from RAM. These numbers are **logical file bytes**, not physical SSD bandwidth.

**At [524,288 tokens](scaling.md)**, the mapped reader was the slowest of seven. Its median first prediction took 16.26 s. Four workers using a no-cache hint with staged weights took 5.92 s.

**Why this still matters at 4M.** At the same compression ratio a single pass would read about 90.25 GB. A two-second first prediction would require at least 45 GB/s of logical KV throughput with this algorithm. Linear extrapolation of 0.554 s gives about 8.9 s just to decode at 4M. A 90 GB cache would exceed this laptop's RAM. The timing projection is neither a measurement nor a lower bound for other algorithms.

## Reproduce

[Build the first 131,072 positions](segmented_dense.md#grow-the-prefix) and run its probes first. Use a fresh report path on each run. The optional no-cache hint is specific to macOS.

```bash
dir=results/long
build=results/seg-262144.json
probe=results/probe-262144-after.json
python experiments/segmented_dense.py --native runs/overnight/native-reference.json \
  --tokens 4194304 --through 262144 --extrapolate --checkpoint-layers 4 --reserve-gb 24 \
  --directory "$dir" --resume --out "$build"
python experiments/packed_probe.py --directory "$dir" --build "$build" \
  --after --extrapolate --out "$probe"
python experiments/packed_probe.py --directory "$dir" --build "$build" \
  --after --extrapolate --resident --parallel --reference "$probe" --out results/fast-262144.json
python experiments/packed_probe.py --directory "$dir" --build "$build" \
  --after --extrapolate --resident --mapped --reference "$probe" --out results/mapped-262144.json
python experiments/full_reference.py --build "$build" --probe "$probe" --extrapolate \
  --checkpoint results/ref-262144 --checkpoint-layers 2 --out results/audit-262144.json
python experiments/packed_draft.py --directory "$dir" --build "$build" \
  --extrapolate --reference "$probe" --out results/draft-262144.json
python experiments/packed_bandwidth.py --build "$build" --directory "$dir" \
  --rounds 4 --nocache --out results/bandwidth-262144.json
python experiments/packed_bandwidth.py --build "$build" --directory "$dir" \
  --rounds 4 --nocache --mapped --out results/bandwidth-mapped.json
```
