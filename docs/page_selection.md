# Can we skip low-scoring KV pages without changing predictions?

**On three prompts after 262,144 tokens, a score threshold preserved 12/12 prediction records.** Replacing a fixed fraction of pages changed attention values even when we kept 93.75% of the history. Neither result guarantees future predictions.

## First test · keep a fixed fraction

We scored all historical keys against the six queries sharing each KV head. For every 128-row page, we kept the strongest match relative to each query’s best logit, including the private suffix. A page survives if it ranks highly for even one query.

| On the second prediction of prompt 0 | Keep 6.25% | Keep 50% | Keep 93.75% |
|---|---:|---:|---:|
| [2,048 positions](../runs/research/effect-2048.json), zero discarded values | 40,980 | 34,144 | 20,707 |
| 2,048 positions, remove keys and values | 41,863 | 35,885 | 21,020 |
| [262,144 positions](../runs/research/effect-262144.json), zero discarded values | 35,971 | 12,794 | 1,076 |
| 262,144 positions, remove keys and values | 35,701 | 12,491 | 1,083 |

Each cell counts **different BF16 attention values out of 43,008** across 28 layers, two KV heads, six queries and 128 channels. The [diagnostic](../experiments/page_effect.py) always passed the original dense result to the next layer. It compared both baseline predictions with an independent full-width audit. Zeroing values preserves the attention dimensions. Removing rows can also change reduction order. The processes peaked at [0.87 GB](../runs/research/effect-2048.time) and [1.74 GB](../runs/research/effect-262144.time).

## Second test · require a gap for all six queries

The [threshold experiment](../experiments/gapped_pages.py) computes per-coordinate minimum and maximum keys for each page. [Quest](https://arxiv.org/abs/2406.10774) also uses page extrema for query-dependent selection. Here we kept the original tensor shape to test numerical agreement with the exact reader.

1. For a positive query coordinate, use the page maximum. For a negative one, use the minimum. Sum the products and apply the attention scale to estimate an upper bound for each query.
2. Always retain the first and last page and each query’s highest-bound page. Score their actual keys together with the private suffix to obtain a lower estimate of the best score.
3. Consider a page weak only if **all six** upper estimates fall below their respective best retained scores by more than the specified gap. Keep one weak page, use its first key for all omitted rows and set their values to zero.
4. Forward the modified result even when it differs. We compare against dense attention at the current inputs and separately check complete predictions against the [independent audit](../runs/research/audit-262144.json).

| Gap | Replaced page uses / 1,032,192 | Groups affected / 504 | BF16 differences / 387,072 | Prediction records matched | Peak process |
|---|---:|---:|---:|---:|---:|
| [24](../runs/research/gap24-262144.json) | 21,409 (2.07%) | 30 | 0 | 12/12 | [1.74 GB](../runs/research/gap24-262144.time) |
| [8](../runs/research/gap8-262144.json) | 60,913 (5.90%) | 76 | 0 | 12/12 | [1.76 GB](../runs/research/gap8-262144.time) |

- A record includes the greedy ID and digests of the hidden state and all 151,936 BF16 logits. Each prompt starts after the full 262,144 positions, extrapolating Qwen's original rotary settings beyond 131,072.
- Three prompts × three single-token steps × 28 layers × two heads gives 504 groups. The initial prompt pass was dense. Counts include groups that had nothing to replace. The same historical page can occur in nine different decisions.
- **This simulation still read the entire archive.** Three prompts shared each scan, consuming 22.56 GB across four scans. The selected pages differ across queries. Substitutions in one branch may save no disk traffic in a shared batch.
- The score estimates use floating point. They do not prove equality of softmax normalization, values or rounded outputs. These are development results on three known prompts. We did not retrain the model.

## Reproduce

Prepare the [2K control](full_reference.md) and [262K archive](extended_cache.md). Run before appending to the latter.

```bash
python experiments/page_effect.py --directory results/segment-smoke \
  --build results/segment-smoke.json --audit results/audit-2048.json \
  --question 0 --out results/effect-2048.json
args=(--directory results/long --build results/seg-262144.json \
      --audit results/audit-262144.json --extrapolate)
/usr/bin/time -lo results/effect-262144.time python experiments/page_effect.py \
  "${args[@]}" --question 0 --out results/effect-262144.json
for gap in 24 8; do
  /usr/bin/time -lo "results/gap$gap-262144.time" python experiments/gapped_pages.py \
    "${args[@]}" --probe results/probe-262144-after.json --gap "$gap" \
    --out "results/gap$gap-262144.json"
done
```

## Can we avoid reading those pages?

**Yes, for a small fraction of the payload.** The [selective reader](../experiments/selective_read.py) requested **2.94 GB less** over 12 separate prediction steps. The extra layout cost 1.21 GB on disk, plus a 13.76 MB in-memory index. The results do not establish faster inference.

| Three separate four-token requests at 262,144 tokens | [Original layout](../runs/research/probe-262144-after.json) | [Selective reads](../runs/research/selective-262144.json) |
|---|---:|---:|
| Compressed payload requested | 67.69 GB | 64.75 GB |
| Original KV files | 5.64 GB | 5.64 GB |
| Additional temporary files | — | 1.21 GB |
| Unread pages in indexed layers | — | 59,677 / 221,184 |
| Greedy IDs, hidden and logit digests matching the independent audit | 12/12 | 12/12 |

- **Costs** · 56.80 GB came from the original files and 7.94 GB from smaller pages. That saves **4.34%** of read payload across the three requests, or **5.79%** across just the nine continuation steps. The [process](../runs/research/selective-262144.time) peaked at 1.57 GB. Building the temporary layout took 6.58 s of the 193.94 s trial on a shared machine.
- **Baseline** · We compare logical compressed payloads for the same 12 calls, excluding separate setup and verification. These counts exclude writes, in-memory index access and OS read amplification. When three requests arrive together, the [shared reader](attention_checks.md#can-three-independent-prompts-share-four-reads) already needs only 22.56 GB including verification. We have not combined the two methods.
- **Selection** · We chose zero-based layers 0, 3, 9, 13, 18 and 19 after the simulation, and reused the same prompts. The reader verifies each original file on the first full pass, then saves smaller 128-row page pairs for these layers. It retains each page's position, lengths, digest and BF16 key extrema in RAM. Every prompt pass reads the whole original payload. Only single-token continuations use the secondary layout and gap 8.
- **Integrity** · The reader checks every page it requests. A [corruption test](../experiments/test_selective_read.py) shows that a damaged skipped page stays undetected until a later read. Each file is temporary. Original packed files and the input tape are unchanged.
- **Interpretation** · The preceding simulation counted all 387,072 values. Among groups whose inputs actually changed, **23,040/23,040** values at gap 24 and **58,368/58,368** at gap 8 matched their dense controls. Neither test proves exactness on new queries.

Run after setting the 262K arguments above, before extending the archive. Leave space for the temporary files under the output directory.

```bash
/usr/bin/time -lo results/selective-262144.time python experiments/selective_read.py \
  "${args[@]}" --probe results/probe-262144-after.json --gap 8 \
  --out results/selective-262144.json
```

## Does the gap rule transfer to new prompts?

**24/24 score records matched on 12 unseen Python excerpts.** We froze gap 8 before testing. The [new run](../runs/research/page-holdout.json) modified 85,321 of 1,376,256 page uses (6.20%). The 109 affected groups contained 83,712 BF16 values. Every one matched the dense result.

- **Inputs** · The [sampler](../experiments/page_holdout.py) picks 12 nonoverlapping excerpts from the tape **after** position 262,144. Lengths range from 3 to 91 tokens. Each excerpt becomes a separate prompt appended to the same 262K context.
- **Predictions** · Score the next token after each prompt. Then provide the actual next token from the source and score again. Only the second step substitutes pages. These are 24 teacher-forced comparisons. Matching the reference does not establish that the prediction is the correct source token.
- **Reference** · A fresh decoder reads both heads together and checks every historical KV tensor against the earlier full-width build from position zero. It processes the same inputs independently of the proposed outputs. All 24 greedy IDs, hidden digests and logit digests matched.
- **Scope** · This is the all-layer simulation. It reads every file. The separate 4.34% disk saving above has only been measured on the three development prompts. The [process](../runs/research/page-holdout.time) including both decoders peaked at 1.65 GB and took about seven minutes on a shared machine.

Use the 262K build with its full 4M token tape and the independent audit.

```bash
/usr/bin/time -lo results/page-holdout.time python experiments/page_holdout.py \
  --directory results/long --build results/seg-262144.json \
  --audit results/audit-262144.json --extrapolate --gap 8 --steps 2 \
  --out results/page-holdout.json
```

## How much data would an ideal page selector need?

For **one** continuation step, even an optimistic estimate needs **30.50% of the compressed payload** to keep 99% of the attention probability in every query head. That misses a 10× read reduction for this layout and coverage objective. It is not a lower bound for all attention algorithms or a test of bitwise equivalence.

| Probability retained per query | Rows in 8-row pages | Rows in 32-row pages | Rows in 128-row pages | Compressed payload in 128-row pages |
|---|---:|---:|---:|---:|
| 90% | 7.54% | 9.24% | 10.91% | 10.88% |
| 99% | 24.17% | 27.60% | 30.53% | 30.50% |
| 99.99% | 57.91% | 61.45% | 64.15% | 64.12% |
| 99.9999% | 76.98% | 78.90% | 80.28% | 80.25% |
| 99.999999% | 85.69% | 86.54% | 87.14% | 87.11% |

- **Sample** · The [diagnostic](../experiments/page_mass.py) observed the second step of prompt 0 at 262,144 tokens. Both baseline prediction records matched the independent audit. We recomputed probabilities with FP64 arithmetic on Qwen's BF16 queries and keys. This estimates attention mass and does not replicate MLX's internal rounding.
- **Optimistic estimate** · Each query already has its private suffix. Subtract that probability from its required coverage, down to zero. For each of six queries sharing a KV head, take the highest-mass history pages first. Repeat for the sum of all six requirements. A shared selection must cost at least the largest of those seven lower estimates. Sum over the 56 KV heads. The [tests](../experiments/test_page_mass.py) check this calculation against exhaustive enumeration on small instances.
- **Compressed cost** · We repacked each 128-row K/V pair and priced it at its measured size. For the last column only, sort by probability per byte and allow a fraction of the final page. Ignore all index and selection costs. The 5,640,702,624-byte total excludes framing. The original larger-page layout used 5,640,617,700 bytes.
- **Limits** · The [measurement](../runs/research/mass-262144.json) reads the entire archive and looks at the scores before choosing pages. It does not implement this ideal selector. The [process](../runs/research/mass-262144.time) peaked at 1.65 GB. Retaining probability mass does not guarantee the same output, and some outputs can match even with lower coverage.

```bash
/usr/bin/time -lo results/mass-262144.time python experiments/page_mass.py \
  --directory results/long --build results/seg-262144.json \
  --audit results/audit-262144.json --probe results/probe-262144-after.json \
  --extrapolate --question 0 --out results/mass-262144.json
```

## Can keeping the strongest pages preserve a prediction?

**One token choice changed at every tested cutoff, even at 99.999% coverage.** The same prompt switched from ID 19561 to 460 each time. All 12 full prediction records changed at every cutoff. [Raw scores](../runs/research/mass-choices.json) · [2.18 GB process peak](../runs/research/mass-choices.time)

| Probability target per query | Selected packed bytes | Greedy IDs matched | Full records matched |
|---|---:|---:|---:|
| Dense control | 100% | 12/12 | 12/12 |
| 90% | 14.68% | 11/12 | 0/12 |
| 99% | 35.45% | 11/12 | 0/12 |
| 99.9% | 53.19% | 11/12 | 0/12 |
| 99.99% | 66.24% | 11/12 | 0/12 |
| 99.999% | 75.42% | 11/12 | 0/12 |

Six dense answers picked the same ID, 271. The small, repetitive sample illustrates a failure of this selection rule. It cannot establish an agreement rate on arbitrary inputs. The experiment read **11.28 GB** across the two passes, including every page.

A 90% probability target looked promising in the single-step estimate above. To test it, [run the model through all 28 layers](../experiments/mass_choices.py) on the 12 excerpts from the [page test](../runs/research/page-holdout.json). These excerpts are now development examples.

- **Control** · Start with dense attention on each prompt and check all 12 predictions. Feed the actual next source token. At this second step compare six branches per prompt, including an unchanged dense branch. Require all 12 dense records to match the earlier independent reference again.
- **Selection** · Recompute probabilities in FP64 from the current BF16 keys and queries at every layer. Keep the private suffix. Each of six queries sharing a KV head adds the highest-probability 128-row pages until it reaches the target. Use their union in source order. Subsequent layers receive the changed activations.
- **Two scores** · Count matching greedy token IDs and complete matching records separately. A complete match includes the hidden and vocabulary digests. Gathering fewer rows can change both the softmax and the kernel's rounding.
- **Cost** · Price each query separately using actual compressed lengths after repacking into 128-row pages. Both passes read all keys and values. The percentage estimates the bytes selected after scoring. It cannot establish a speedup.

Run before extending the 262,144-token archive. Keep its original 4M tape and manifest.

```bash
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/time -lo results/mass-choices.time \
  python experiments/mass_choices.py --directory results/long \
  --build results/seg-262144.json --control runs/research/page-holdout.json \
  --extrapolate --out results/mass-choices.json
```
