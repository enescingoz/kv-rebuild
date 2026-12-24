# A 4M-token test of one dense layer

**3.60 GB peak process footprint.** At 4,194,304 tokens, the first layer's two KV heads matched the dense control by digest. All 786,432 hidden values in the final 512 positions also matched. Only the first of 28 layers ran. This experiment produces no vocabulary logits or whole-model predictions.

| At 4M tokens | Wide projection | Dictionary with repeated buffer updates | Direct gather |
|---|---:|---:|---:|
| Layers tested | 1/28 | 1/28 | 1/28 |
| KV heads matched by digest | Reference | 2/2 | 2/2 |
| Final 512 positions, hidden values matched by digest | Reference | 786,432/786,432 | 786,432/786,432 |
| Peak process footprint | 🔴 [7.39 GB](../runs/overnight/aligned-full.time) | [6.49 GB](../runs/overnight/aligned-dictionary.time) | 🟢 [3.60 GB](../runs/overnight/aligned-gather.time) |
| KV materialization | 4.47 s | 11.14 s | 0.33 s |
| Final 512-row forward with prepared KV | 2.53 s | 2.04 s | 2.11 s |
| Total including verification hashes | [8.85 s](../runs/overnight/aligned-full.json) | [15.57 s](../runs/overnight/aligned-dictionary.json) | [4.96 s](../runs/overnight/aligned-gather.json) |

Times are single observations on a shared machine. They exclude model loading, tokenization and archive preparation. All runs loaded the base model, released layers 2–28 and tested six lengths from 8,192 through 4,194,304. The process peaks include initialization. The JSON identity describes the original checkpoint and its *hypothetical whole-model* KV size.

## How it works

1. At the first layer, the input to a token's key and value projections depends only on its embedding. Compute the projections for each of 23,585 distinct token IDs in the Python sample, in batches of 512. The resulting table occupies 24,151,040 bytes. Direct gather built this table and the array of row indices in 0.26 s.
2. Use the ID sequence to gather one KV head for every position. Apply the position-dependent rotary embedding to keys. Compute attention over the entire prefix for the last 512 queries of that head's group. Repeat for the second head. Combine all 12 query heads before the output projection and MLP.
3. Compare the full K, V and final-block hidden digests to a separate process that projected every input token and ran both KV heads together. For all five lengths at or above 131,072, also compare the first 131,072 KV positions to an independent [stock whole-model run](dense_archive.md).

The table alone cannot perform this computation. At 4M one materialized KV head still occupies **2 GiB**, and the dense attention kernel reads it for each batch of queries. We skipped the earlier query outputs because they cannot affect the first layer's K and V. Later layers require those outputs. The [repeated-value check](../runs/overnight/shared-values.json) found zero matching full vectors at repeated tokens in every later layer.

## An important negative control

With 8,192-token projection tiles the [wide](../runs/overnight/layer-full.json) and [dictionary](../runs/overnight/layer-dictionary.json) implementations agreed with each other, yet **both failed** the independent 131,072-token KV checksum. Keeping the original 512-row BF16 projection shape restored agreement. Matching a second implementation alone would have missed the problem.

Above 131,072, these are extrapolated position indices. No result establishes the quality of Qwen outside its trained range. No retraining or position scaling was used.

## Reproduce

Use the [stock reference](dense_archive.md#reproduce). Leave enough memory for the wide control.

```bash
ref=results/native-reference.json
/usr/bin/time -l -o results/aligned-full.time python experiments/first_layer.py full --aligned --native "$ref" --out results/aligned-full.json
for mode in dictionary gather
do
  /usr/bin/time -l -o "results/aligned-$mode.time" python experiments/first_layer.py "$mode" --aligned --native "$ref" \
    --control results/aligned-full.json --out "results/aligned-$mode.json"
done
```

To repeat the negative control, omit `--aligned` from both the full and dictionary calls and choose new filenames. The negative control tests one and 64 query rows. The aligned runs test 512 query rows.

## Can we query after the last archived token?

The table above checks the last 512 positions *inside* the input. The [follow-up experiment](../experiments/query_boundary.py) appends three prompts separately *after* all 4,194,304 positions. Each prompt is followed by the same fixed newline so both readers see identical inputs. This checks prompt and one-token attention shapes. A fixed newline gives no information about which token the model would generate.

**All 56,832 first-layer hidden values matched by digest** across the three prompts and three fixed newline steps. Of the two packed readers, only the direct reader stayed under 5 GB.

| After the full 4M input | Peak process | Median prompt | Median newline |
|---|---:|---:|---:|
| [Full-width reference](../runs/research/boundary-reference.json) | 🔴 [7.35 GB](../runs/research/boundary-reference.time) | 0.369 s | 0.075 s |
| [Direct](../runs/research/boundary-direct.json) | 🟢 [4.48 GB](../runs/research/boundary-direct.time) | 1.090 s | 0.290 s |
| [Keys read ahead](../runs/research/boundary-keys.json) | 🔴 [5.33 GB](../runs/research/boundary-keys.time) | 1.822 s | 0.770 s |

The direct reader built 3,237,457,904 bytes of temporary packed KV for **one layer** in 7.07 s. Each packed reader requested 19,424,747,424 bytes across the six steps. These are logical reads. Prompt timing includes workspace allocation and the first layer's computation. The context setup, packing and verification are separate. Peak process memory covers the entire command. These measurements exclude the other 27 layers and cannot predict whole-model latency.

- **Control** · Project all positions in 512-row batches. Keep both KV heads in the MLX-LM cache and use the stock first decoder block for the new inputs.
- **Direct** · Build 32 temporary packed segments by gathering projected keys and values. Read one head at a time through the disk-backed decoder.
- **Keys** · Load the next head’s keys while computing attention for the current head. Reuse the value buffer only after the GPU finishes.
- **Checks** · Require identical prefix K and V digests, then compare the hidden-state digests and element counts at both steps for all three prompts. Each packed reader must read six full copies of the first layer’s packed payload.

Run after the aligned full projection above. The control needs more memory than the readers. The explicit extrapolation flag keeps the original rotary settings beyond 131,072 positions. The process peaks include both preparing the cache and running the queries.

```bash
control=results/aligned-full.json
ref=results/boundary-reference.json
/usr/bin/time -lo results/boundary-reference.time python experiments/query_boundary.py reference \
  --control "$control" --extrapolate --out "$ref"
for mode in direct keys
do
  /usr/bin/time -lo "results/boundary-$mode.time" python experiments/query_boundary.py "$mode" \
    --control "$control" --reference "$ref" --extrapolate --out "results/boundary-$mode.json"
done
```

## Can both heads fit at 4M?

**Yes at layer one.** The [new control](../experiments/stream_boundary.py) retained both complete KV heads and the original 512-row projection shapes. It [peaked at 4.76 GB](../runs/research/stream-boundary.time) across the command, including the extra checks below. The earlier control peaked at 7.35 GB. Both projected every position independently.

| 4,194,304-token input · layer 1 of 28 | [Measured result](../runs/research/stream-boundary.json) |
|---|---:|
| Both BF16 heads including 512 spare positions | 4,295,491,584 bytes |
| Prefix K and V | Both full digests matched before and after all branches |
| Last 512 hidden rows | 786,432/786,432 values matched by digest |
| Three prompts and three fixed newline steps | 56,832/56,832 values matched by digest |
| Raw attention differences across widths 6, 7 and 8 | 60/32,256 before the [rounding fix](full_reference.md#can-correct-token-choices-hide-numerical-errors), 0/32,256 after |

The verifier releases the embedding weights after extracting a 72,453,120-byte table of **raw input embeddings**. It projects all keys and values in order and writes them directly into shared buffers. It skips earlier attention outputs because only the first layer can generate its KV without them. Later layers need those outputs. This run produced no vocabulary scores. It tests the memory cost of one full-width layer and numerical agreement on selected rows.

Run after the original full projection and prompt controls above. Optionally add `--tape results/long/history.qbc` to reuse a matching [segmented build](segmented_dense.md) input. The reported run used the archive. Without that flag the script regenerates the same input from source. Both paths verify the input and archive hashes.

```bash
/usr/bin/time -lo results/stream-boundary.time python experiments/stream_boundary.py \
  --control results/aligned-full.json --reference results/boundary-reference.json \
  --extrapolate --out results/stream-boundary.json
```
