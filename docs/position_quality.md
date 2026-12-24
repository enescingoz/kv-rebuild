# Does full-attention Qwen still predict useful text beyond 131K?

**Exact replay can preserve poor predictions.** The same three Python blocks scored **77.17%** next-token accuracy when read alone, **71.36%** after 131,072 earlier tokens and **8.74%** after 262,144. The decline continued through 786,432. All six original block checks still matched.

[Measurement code](../experiments/position_quality.py) · [Raw scores](../runs/research/quality-786432.json) · [Reproduce](#reproduce)

**Follow-up** · [Adjusting older keys at query time](rotary_distance.md) improved accuracy on these three blocks after 262,144 tokens. The adjusted path changes Qwen’s predictions.

## Identical text after different histories

We used three 512-token blocks from offsets 1,048,576, 2,097,152 and 3,145,728 in the 4M Python tape. All three are beyond the longest prefix in this test. Each run got the actual preceding tokens in the block, so a wrong prediction had no effect on the next one. Each block provided 511 targets.

| Prior tokens | Correct out of 1,533 | Accuracy | Mean loss in nats |
|---|---:|---:|---:|
| Fresh block | 1,183 | 77.17% | 0.999 |
| 131,072 | 1,094 | 71.36% | 1.296 |
| 262,144 | 134 | 8.74% | 6.330 |
| 393,216 | 101 | 6.59% | 6.418 |
| 524,288 | 82 | 5.35% | 7.208 |
| 655,360 | 72 | 4.70% | 8.044 |
| 786,432 | 69 | 4.50% | 7.971 |

- **Setup** · Qwen2.5-1.5B BF16, causal attention, base 1,000,000, no rotary scaling or sliding window. The configured limit is 131,072. Even the shortest nonempty prefix in this table places the new block beyond that limit.
- **Fresh block** · Apply the stock decoder to each block separately starting at position zero. The other rows keep all earlier positions in attention. Both position and preceding content change.
- **Measurement** · Compare the top logit to the actual next ID. Loss is the negative natural log of the probability given to that ID, averaged over targets. Smaller is better. Training data overlap is unknown.
- **Limits** · We designed the test after seeing repetitive four-token completions. This small sample measures next-token prediction on code. It cannot identify a unique cause or measure factual recall. A reader using retrieved passages in a short prompt is a separate experiment.

## What if the next block belongs to the history?

The second check uses the original last 512 tokens of each prefix. Each row has its own block, so compare the two columns within a row. The full-width control and the packed run matched by digest on the normalized hidden states of all 512 positions and the last vocabulary vector at each boundary.

| Block ending at | Same block alone | With preceding history |
|---|---:|---:|
| 131,072 | 311/511 | 327/511 |
| 262,144 | 397/511 | 57/511 |
| 393,216 | 336/511 | 36/511 |
| 524,288 | 279/511 | 35/511 |
| 655,360 | 380/511 | 23/511 |
| 786,432 | 368/511 | 24/511 |

The 262,144 row also matches the [from-zero full-width audit](../runs/research/audit-262144.json). The remaining boundaries use the [separate million-token run](../runs/overnight/million-build.json). Agreement checks numerical behavior. It gives no guarantee of a correct answer.

## Every adjacent pair through 262,144

**The decline also appears in the original full-width run.** Over the first 131,072 prediction positions, Qwen chose the actual following ID **76.56%** of the time. Over the remaining 131,071 it scored **31.69%**. The final 32K reached **10.63%**.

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

- **Input** · The [independent decoder run](../runs/research/audit-262144.json) processed 262,144 consecutive Python tokens from zero, with all 28 layers and unscaled RoPE. We verified the file digest, read the saved BF16 states before final normalization and excluded the 43 extra rows used for the three prompt branches.
- **Alignment** · Offset *i* predicts ID *i + 1*. Each block includes its transition into the next block, even at the 131,072 boundary. The last position has no target. Every prediction uses the actual preceding IDs.
- **Scoring** · The [CPU scorer](../experiments/reference_quality.py) applies final normalization and the tied vocabulary projection in 128-row tiles. Each bin contains different source code. The test measures this stream only. It cannot isolate the contribution of context length or predict general question-answering performance.
- **Precision check** · We also projected a single final row per checkpoint at 256 native block boundaries and the end of the extended run. Against the saved GPU reference, **257/257** top choices, **41/257** normalized block digests and **0/257** entire logit vectors matched. This CPU pass measures accuracy. The separate [GPU comparison](extended_cache.md#independent-check) tests bit equality.
- **Cost** · [Scoring](../runs/research/cpu-reference-262144.json) took 851.80 s with a [0.80 GB peak process footprint](../runs/research/cpu-reference-262144.time). This excludes the original full-attention run and its saved states.

### Repeat the CPU check

Run the [262,144-token reference](extended_cache.md#reproduce) through the `full_reference.py` step. Keep its checkpoint directory. Use the exact control file produced alongside that checkpoint. A progress file saves every 8,192 positions.

```bash
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /usr/bin/time -lo results/cpu-reference-262144.time python experiments/reference_quality.py \
  --control results/audit-262144.json --native runs/overnight/native-reference.json \
  --checkpoint results/ref-262144 --progress results/cpu-reference-262144.progress \
  --out results/cpu-reference-262144.json
```

## Reproduce

Complete the [786,432-token build](scaling.md#reproduce). Keep its active manifest until the quality check finishes. The command needs the archive and base model. It reports counts and digests without copying Python text into the results.

```bash
/usr/bin/time -lo results/quality-786432.time python experiments/position_quality.py \
  --directory results/long --build results/seg-786432.json --extrapolate \
  --offsets 1048576 2097152 3145728 --out results/quality-786432.json
```

The process [peaked at 1.67 GB](../runs/research/quality-786432.time) and the experiment took 228.49 s, excluding earlier cache construction. The 24 branches shared one 16.92 GB logical read of packed KV after the file integrity check. All branches had known input IDs. Free generation has a different cost.

## Does the position number alone change the prediction?

**Moving the isolated blocks to the end of a 4M window changed accuracy by 0.23 percentage points.** On the second half of this sample, restoring the actual earlier history at the original positions changed accuracy by 39.54 points. High position numbers alone do not explain the observed decline.

| [Same 32 sampled Python blocks](../runs/research/offset-control.json) | First 16 blocks, 8,176 targets | Second 16, 8,176 targets | All 16,352 targets |
|---|---:|---:|---:|
| Each block alone from position 0 | 64.42% | 68.70% | 10,884 · 66.56% |
| Each block alone at its original position | 64.30% | 68.46% | 10,854 · 66.38% |
| Each block alone from position 4,193,792 | 64.16% | 68.49% | 10,846 · 66.33% |
| [Actual history at its original position](../runs/research/cpu-reference-262144.json) | 75.05% | 28.91% | 8,500 · 51.98% |

The first half lies inside Qwen's configured 131,072 positions. The second half lies beyond it. The samples differ from the three fixed blocks at the top of this page. These scores compare counts on matching targets. A similar number correct can hide different token predictions.

The [offset control](../experiments/offset_control.py) tests the final 512-token block of every 8,192-token bin in the CPU report. Each of these 32 blocks is scored with three rotary position offsets, starting from zero, its original location and 4,193,792. Each isolated run attends only to that block. The comparison with history uses the 511 within-block targets from the original report.

The [first attempt](../runs/research/offset-control-first.time) stopped after a checkpoint. The [resumed process](../runs/research/offset-control.time) completed all 32 blocks. Recorded compute across the checkpoints took 1,950 s. Peak process footprint across both attempts was 0.82 GB.

This isolates a change to the position numbers on the same short input. The largest offset places the last ID at position 4,194,303. The test cannot establish full attention over four million tokens. The isolated runs use the CPU for all layers, while the archived full-history states came from a GPU decoder.

```bash
VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/bin/time -lo results/offset-control.time python experiments/offset_control.py \
  --scores results/cpu-reference-262144.json --extrapolate \
  --progress results/offset-control.progress --out results/offset-control.json
```
