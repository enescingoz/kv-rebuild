# Can changing old keys improve a long-context prediction?

**8.74% → 65.56% next-token accuracy** on three Python blocks after a real 262,144-token history. Adjusting how Qwen reads distant keys improved all three blocks. A recent-only control reached 44.88%. The original model scored 77.17% on these blocks alone.

**This changes the model’s predictions.** We keep the [exact verification benchmark](full_reference.md) separate. The largest real history tested on this page is 262,144 tokens. The 4M number below is a position used in a diagnostic.

## Real history, same stored KV

| Attention for the next 512 positions | Block A | Block B | Block C | Overall | Mean loss |
|---|---:|---:|---:|---:|---:|
| Unmodified, all 262,144 keys | 39 | 33 | 62 | 134/1,533 · 8.74% | 6.330 |
| Only the latest 16,384 keys | 229 | 192 | 267 | 688/1,533 · 44.88% | 3.405 |
| Adjust 24 slow rotary pairs on older keys | 318 | 312 | 375 | **1,005/1,533 · 65.56%** | 1.798 |
| [Fresh block, no earlier keys](position_quality.md) | 395 | 379 | 409 | 1,183/1,533 · 77.17% | 0.999 |

- **Three paired observations** · Each block supplies 511 next-token targets with the true preceding tokens. Reported loss is the mean negative log probability of each target in nats. The targets within a block are correlated. These development samples were already familiar from [earlier tests](position_quality.md).
- **Same history** · All three branches start with [independently checked KV](../runs/research/audit-262144.json). The recent-only branch keeps the last 16K of those states, which were themselves computed from the full history. Each unmodified branch must reproduce the previous hidden and last-logit digests and block scores.
- **Resource cost** · Each process loaded one 5.64 GB packed prefix and checked both K and V in all 28 layers. The largest peak was 1.72 GB. Each run timed all three branches together, including validation. Those times are unsuitable for estimating single-query latency.
- **Scope** · Improved code prediction can come from reducing interference. These scores alone cannot tell us whether Qwen used a particular old fact, retained every detail or would improve on new text.

| Token offset of the test block in the source tape | Scores | Peak process |
|---|---|---:|
| 1,048,576 | [Block A](../runs/research/slow-1048576.json) | [1.67 GB](../runs/research/slow-1048576.time) |
| 2,097,152 | [Block B](../runs/research/slow-2097152.json) | [1.72 GB](../runs/research/slow-2097152.time) |
| 3,145,728 | [Block C](../runs/research/slow-3145728.json) | [1.72 GB](../runs/research/slow-3145728.time) |

## What changes in the model?

[The experimental reader](../experiments/slow_keys.py) changes the rotation of old keys when it loads a layer. It leaves the stored KV, weights, historical values and suffix position settings alone. New hidden states can diverge after layer one. No training or full-history prefill is repeated by the reader.

1. Let `d = 262144 − k` be the distance from the first query row to historical row `k`. Keep all keys within the latest 16,384 positions unchanged.
2. For older keys, set `d′ = 16384 + (d − 16384) / 16` on the slowest 24 of 64 rotary pairs. The oldest effective distance becomes 31,744 for these pairs. For suffix row `t`, that distance becomes `d′ + t`. The other 40 pairs retain their original distances.
3. Rotate the stored key by the positive correction `(d − d′) × 1000000^(−i/64)` for each pair `i = 40…63`. Channel `i` pairs with `i + 64`. Use FP32 for the rotation and round back to BF16. Already rounded historical keys and hidden states remain a source of error.

The [Qwen2.5 report, §3.3](https://arxiv.org/html/2412.15115v1#S3.SS3) describes a 32,768-token final training length for this family outside Turbo and additional methods for longer inference. The installed checkpoint specifies 131,072 positions. Our original MLX control uses base 1,000,000 with no scaling or sliding window. Related work includes [YaRN](https://arxiv.org/abs/2309.00071), [Self-Extend](https://arxiv.org/abs/2401.01325) and [analysis of rotary frequencies](https://arxiv.org/abs/2410.06205). This experiment evaluates a particular query-time change to a frozen cache.

## What happens if only the distance changes?

Keep the first 16,384 historical tokens fixed. Move a 512-token test block by changing its rotary position. Repeat without the historical tokens at exactly the same position. **No padding or intermediate keys** fill the gap. The test loads a verified 131,072-token layer before trimming it. At most 16,896 rows participate in attention.

| Start position of test block | Block alone | Same 16,384 historical keys |
|---:|---:|---:|
| 16,384 | 77.17% | 75.86% |
| 131,072 | 77.36% | 73.65% |
| 262,144 | 77.36% | 16.57% |
| 4,193,792 | 77.23% | 5.41% |

The drop appeared on all three blocks with distant history. Changing the absolute position of an isolated block had little effect here. The original contiguous block at 16,384 matched stock Qwen’s hidden and logit fingerprints. [Distance code](../experiments/gap_quality.py) · [Scores](../runs/research/gap-quality.json) · [1.07 GB peak](../runs/research/gap-quality.time)

At position 4,193,792 we next changed only selected rotary pairs in the suffix queries and keys. Those pairs see the adjacent position 16,384 instead. The same shift for both preserves internal relative phases in real arithmetic. We measured the isolated controls to expose any finite-precision changes.

| Pairs moved to the adjacent position | With fixed history | Block alone |
|---|---:|---:|
| None | 83/1,533 · 5.41% | 77.23% |
| Fastest 24 | 90/1,533 · 5.87% | 77.30% |
| Slowest 24 | **1,138/1,533 · 74.23%** | 76.97% |
| All 64 | 1,163/1,533 · 75.86% | 77.17% |

Moving none or all reproduced the corresponding distant or adjacent fingerprints for all three blocks. This motivated the real-history experiment above. [Rotary pair code](../experiments/gap_bands.py) · [Scores](../runs/research/gap-bands.json) · [1.05 GB peak](../runs/research/gap-bands.time)

## Does the answer follow a changed fact?

On a separate [rare-token lookup test](passage_use.md) with 262,144 actual tokens, the adjusted scores favored keeping the source in all eight cases. Greedy recall was still **0/8**.

**16/30 names were correct in both versions after moving the slow pairs.** The unchanged distant branch scored 0/30. Adjacent prompts scored 28/30. A fluent next-token prediction and recall of a changed fact are separate measurements.

The [swap test](../experiments/swapped_facts.py) uses only **4,096 real tokens**, with the same artificial gap as the position test. It changes the position of suffix queries and keys. The real-history experiment above instead rotates stored keys. These tests answer different questions.

| Placement | Correct first tokens / 60 | Both values correct / 30 | Preference reversals / 30 |
|---|---:|---:|---:|
| Adjacent | 58 | 28 | 30 |
| Distant, start at 4,193,792 | 6 | 0 | 0 |
| Move fastest 24 pairs | 6 | 0 | 0 |
| Move slowest 24 pairs | 41 | 16 | 21 |
| Move all 64 pairs | 58 | 28 | 30 |

- **Change the answer** · Insert ten random Python assignments. Swap all ten digits in the second history, keeping every other token identical. Use the same 14-token prompt to ask for the earlier assignment in each version. Recompute each history separately, then check the historical KV digest before and after branching at all 28 layers.
- **Scoring** · Full-vocabulary greedy prediction must match the digit in both versions. A weaker diagnostic asks whether each version strictly prefers its correct digit to the other version’s digit. A third token may still win. Moving all pairs reproduced every adjacent output fingerprint, including the omission control.
- **Omission** · In a third history replace the names with unrelated names while preserving the original digits. Each condition coincided with one of the two digits 6/30 times. There is no correct answer for this control. This does not measure refusal.
- **Limits** · Three seeds vary names, comments, ordering and digit assignments. They reuse the same template and slot positions. The 60 next-token decisions are paired. The model can still fail simple lookups, and this test has no real intervening history across the gap.

| Seed | Both adjacent | Both distant | Both with slow adjustment | Peak process |
|---|---:|---:|---:|---:|
| [60241](../runs/research/swapped-60241.json) | 9/10 | 0/10 | 3/10 | [0.88 GB](../runs/research/swapped-60241.time) |
| [60242](../runs/research/swapped-60242.json) | 9/10 | 0/10 | 6/10 | [0.88 GB](../runs/research/swapped-60242.time) |
| [60243](../runs/research/swapped-60243.json) | 10/10 | 0/10 | 7/10 | [0.88 GB](../runs/research/swapped-60243.time) |

This part needs only the local model and tokenizer.

```bash
mkdir -p results
for seed in 60241 60242 60243; do
  /usr/bin/time -lo "results/swapped-$seed.time" python experiments/swapped_facts.py \
    --seed "$seed" --extrapolate --out "results/swapped-$seed.json"
done
```

## Reproduce

Use the [segmented archive](segmented_dense.md#reproduce) with the first two 131,072-token segments sealed and the complete original Python tape. A longer archive is fine if the first two segment manifests match. The checked-in reports bind the exact input, model, tokenizer outputs and software versions used for the controls.

```bash
cache=results/long
runs=runs/research
mkdir -p results
for offset in 1048576 2097152 3145728; do
  /usr/bin/time -lo "results/slow-$offset.time" python experiments/slow_keys.py \
    --audit "$runs/audit-262144.json" --build "$runs/seg-262144.json" \
    --quality "$runs/quality-786432.json" --directory "$cache" --extrapolate \
    --offsets "$offset" --out "results/slow-$offset.json"
done
/usr/bin/time -lo results/gap-quality.time python experiments/gap_quality.py \
  --native runs/overnight/native-reference.json --build "$runs/seg-131072.json" \
  --quality "$runs/quality-786432.json" --directory "$cache" --extrapolate \
  --out results/gap-quality.json
/usr/bin/time -lo results/gap-bands.time python experiments/gap_bands.py \
  --native runs/overnight/native-reference.json --build "$runs/seg-131072.json" \
  --quality "$runs/quality-786432.json" --directory "$cache" --extrapolate \
  --gap results/gap-quality.json --out results/gap-bands.json
```
