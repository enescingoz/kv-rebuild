# Does full-attention Qwen still predict useful text beyond 131K?

**Exact replay can preserve poor predictions.** The same three Python blocks scored **77.17%** next-token accuracy when read alone, **71.36%** after 131,072 earlier tokens and **8.74%** after 262,144. The decline continued through 786,432. All six original block checks still matched.

[Measurement code](../experiments/position_quality.py) · [Raw scores](../runs/research/quality-786432.json) · [Reproduce](#reproduce)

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

## Reproduce

Complete the [786,432-token build](scaling.md#reproduce). Keep its active manifest until the quality check finishes. The command needs the archive and base model. It reports counts and digests without copying Python text into the results.

```bash
/usr/bin/time -lo results/quality-786432.time python experiments/position_quality.py \
  --directory results/long --build results/seg-786432.json --extrapolate \
  --offsets 1048576 2097152 3145728 --out results/quality-786432.json
```

The process [peaked at 1.67 GB](../runs/research/quality-786432.time) and the experiment took 228.49 s, excluding earlier cache construction. The 24 branches shared one 16.92 GB logical read of packed KV after the file integrity check. All branches had known input IDs. Free generation has a different cost.
