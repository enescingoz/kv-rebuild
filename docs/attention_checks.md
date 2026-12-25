# What can we check at four million positions?

**Both attention paths passed 16 synthetic cases at 4,194,304 positions.** The [whole-model comparison](full_reference.md#predictions-after-each-verified-prefix) reaches 1,048,576. The [real 4M run](first_layer.md) used Qwen’s first layer only.

## Does the GPU read the right rows?

We tested the attention operation with keys and values whose expected outputs we can compute by hand. Both readers use MLX Metal. A known answer can catch an error they share.

| Synthetic BF16 history | Full-width mismatches | Split-head mismatches | Wrong values with mask disabled | Peak process |
|---|---:|---:|---:|---:|
| [2,048 positions](../runs/research/mix-2048.json) | 0 | 0 | 24 | [0.14 GB](../runs/research/mix-2048.time) |
| [4,194,304 positions](../runs/research/mix-4194304.json) | 0 | 0 | 24 | [4.43 GB](../runs/research/mix-4194304.time) |

- **Coverage** · 1,694,208 values per path at each length. Only 23,904 expected values were nonzero. The inputs include distinct rows near the start, midpoint, end, and the second KV head’s 2 GiB byte boundary. Each head has 512 spare positions.
- **Dominant keys** · For widths 1, 5, 6, 7, 8, 9 and 512, a query component of 64 selects a matching key of 64. At scale 1/√128, other key weights round to zero. A stronger key of 96 in the new suffix must change the output only once visible. Disabling the causal mask for width 8 should change exactly 24 values.
- **Equal keys** · For widths 1 and 6, two equal maxima must average two known vectors across all 128 channels. One pair becomes visible partway through the suffix.
- **Limits** · The 4M cache allocation was 4,295,491,584 bytes. There were no weights, language prompts, or other decoder layers in this test. A pass covers only these specific patterns, lengths and query shapes.

## Can we process two consecutive blocks at once?

The [paired experiment](../experiments/paired_attention.py) tested one KV head and six query heads with random nonzero BF16 inputs. We compared two causal 512-row attention calls with a single 1,024-row call. Each median uses six measurements in alternating order after warmup.

| Earlier positions | Two calls | One call | Differences per repeat | Process peak |
|---|---:|---:|---:|---:|
| [2,048](../runs/research/paired-attn-2048.json) | 3.87 ms | 3.52 ms | 0/786,432 | [Log](../runs/research/paired-attn-2048.time) |
| [786,432](../runs/research/paired-attn-786432.json) | 570 ms | 749 ms | 0/786,432 | [Log](../runs/research/paired-attn-786432.time) |

Changing only the second half’s values changed all 393,216 second-half outputs and zero first-half outputs. The longer test was slower with one call, so the builder still uses 512 rows. These single-device timings exclude projections, file reads and most of the model.

## Can fewer calls speed up the million-token build?

**The 512-row calls were faster.** On the final 2,560 positions of the 1,048,576-token Python prefix, we tried four calls of 640 rows in place of five calls of 512. The [experiment](../experiments/retile_attention.py) preserved 512-row Qwen projections, rotary positions and the causal limit for each row.

| First-layer attention, one KV head at a time | Five × 512 | Four × 640 |
|---|---:|---:|
| Median for 2,560 queries per head | **2.65 s** | 3.43 s |
| Unequal BF16 values across both heads per comparison | Reference | **0/3,932,160** |

- Both first-layer KV fingerprints matched the [independent full-width build](../runs/overnight/million-build.json). Changing values from query row 1,041 onward affected 2,114,416 later outputs and zero earlier outputs. Both shapes also agreed after the change.
- [Raw comparisons](../runs/research/retile-1048576.json) · After warming each shape we ran 512, 640, 640, 512 three times per head. Timings include query assembly and synchronization. They exclude projection, importing weights and checking outputs. A second reader shared the GPU. The [test process](../runs/research/retile-1048576.time) peaked at 1.87 GB. We kept 512 in the builder.

```bash
/usr/bin/time -lo results/retile-1048576.time python experiments/retile_attention.py \
  --control runs/overnight/million-build.json --extrapolate --out results/retile-1048576.json
```

## Does running both KV heads together help?

**We found no speedup at 1M positions.** The [paired test](../experiments/head_width.py) kept all 512 query rows and the same random BF16 inputs. It compared two sequential calls with six queries per KV head against a single MLX call with both heads. We warmed both paths, then ran three rounds in split, combined, combined, split order.

| Positions including query tile | Split median | Combined median | Different BF16 values per repeat | Peak process |
|---|---:|---:|---:|---:|
| [2,048](../runs/research/width-2048.json) | 30.81 ms | 10.07 ms | 0/786,432 | [0.12 GB](../runs/research/width-2048.time) |
| [1,048,576](../runs/research/width-1048576.json) | 1.292 s | 1.311 s | 0/786,432 | [1.21 GB](../runs/research/width-1048576.time) |

- In the longer test we overwrote the final 256 value rows of head 2. **196,575** outputs changed in that group, zero in the other group or earlier positions. Both orders still agreed exactly.
- Timing covers attention and synchronization only, excluding file reads, model layers and result assembly. The GPU was shared with a build and reader. The short result is sensitive to scheduling. We retained the split implementation.

```bash
for n in 2048 1048576; do
  /usr/bin/time -lo "results/width-$n.time" python experiments/head_width.py \
    --tokens "$n" --out "results/width-$n.json"
done
```

## Can a build stop between layers?

Use [the builder](../experiments/segmented_dense.py) with `--layer-budget N` to compute at most N more segment layers. The command saves the last completed layer even between regular checkpoints. It exits successfully on a planned stop. Only a finished target produces the requested output report. Reuse the same command with `--resume` and check for the report before starting a reader. Run one writer per directory.

| 2,048-token test | Verified result | Process peaks |
|---|---|---|
| [Four budgeted passes](../runs/research/budget-check.json) | Packed manifest identical to the [uninterrupted build](../runs/research/segment-smoke.json) | [7](../runs/research/budget-0.time), [21](../runs/research/budget-1.time), [9](../runs/research/budget-2.time) and [19](../runs/research/budget-3.time) layer steps |
| [Reopened reader](../runs/research/budget-probe.json) | 12/12 predictions and complete score vectors matched | [1.20 GB](../runs/research/budget-probe.time) |
| [Full-width audit from zero](../runs/research/budget-ref.json) | All 28 layers and 12/12 predictions matched | [0.72 GB](../runs/research/budget-ref.time) |
| [Full-width audit from a 1,024-token anchor](../runs/research/budget-anchored.json) | Verified the anchor and recomputed the last 1,024 positions | [0.74 GB](../runs/research/budget-anchored.time) |

## Which hidden rows matched?

The builder now saves a digest of the BF16 hidden rows at each layer checkpoint. The [additional audit](../experiments/hidden_audit.py) compares whole segments of **final-layer** rows before normalization, then checks selected normalized blocks and one vocabulary vector per block. It excludes the 43 private prompt and continuation rows.

| Reference checkpoint | Raw final rows checked | Normalized 512-row blocks | Logit values | Audit peak |
|---|---:|---:|---:|---:|
| [From zero](../runs/research/final-rows-small.json) | 2,048/2,048 | 4 | 607,744 | [Log](../runs/research/final-rows-small.time) |
| [After anchor](../runs/research/final-rows-anchor.json) | 1,024/1,024 new | 2 | 303,872 | [Log](../runs/research/final-rows-anchor.time) |
| [Earlier 262,144 run](../runs/research/final-rows-262144.json) | No saved raw build digests | 257 | 39,047,552 | [Log](../runs/research/final-rows-262144.time) |

- Every comparison matched by digest. In the older run we checked 256 blocks through 131,072 against stock MLX-LM, then the single block ending at 262,144 against the packed build. The intervening blocks were **not checked**.
- Use `--require-all` to require raw digests for every recomputed position. The [tests](../experiments/test_hidden_audit.py) reject a changed interior byte and incomplete coverage. The audit uses the same Metal runtime and checkpoint as the original run.

## Reproduce

Run on [Apple Silicon](method.md). The marker and timing tests need no model. Capture peaks with `/usr/bin/time -lo results/NAME.time` before each command.

```bash
mkdir -p results
for n in 2048 4194304; do
  python experiments/attention_markers.py --tokens "$n" --out "results/mix-$n.json"
done
for n in 2048 786432; do
  python experiments/paired_attention.py --prefix "$n" --out "results/paired-attn-$n.json"
done
```

Use the [stock and packed controls](full_reference.md#reproduce) generated locally with matching runtimes and inputs. The example uses published controls to check the original configuration.

```bash
ref=runs/research/segment-reference.json
dir=results/budget
build=results/budget.json
probe=results/budget-probe.json
for n in 7 21 9 19; do
  python experiments/segmented_dense.py --native "$ref" --tokens 2048 --segment 1024 \
    --checkpoint-layers 1 --layer-budget "$n" --directory "$dir" --resume --out "$build"
done
python experiments/packed_probe.py --directory "$dir" --build "$build" --after \
  --reference runs/research/probe-2048-after.json --out "$probe"
for mode in fresh anchored; do
  extra=()
  if [ "$mode" = anchored ]; then
    extra=(--anchor runs/research/stock-1024.json --directory "$dir")
  fi
  python experiments/streamed_reference.py --build "$build" --probe "$probe" --direct \
    --checkpoint "results/$mode" "${extra[@]}" --out "results/$mode.json"
  python experiments/hidden_audit.py --native "$ref" --build "$build" --require-all \
    --reference "results/$mode.json" --checkpoint "results/$mode" --out "results/$mode-rows.json"
done
```

For the [262,144-token check](extended_cache.md#independent-check), retain the original full-width audit checkpoint and pass its directory and matching local reports to `hidden_audit.py`. Omit `--require-all` for older builds that lack raw digests.

## Can a chain of checks reproduce a fresh run?

**12/12 predictions and 1,823,232 logits matched stock Qwen at 3,072 tokens.** This is a small control for verifying longer runs a segment at a time. It uses Qwen2.5-1.5B BF16 with the original position settings.

| Step | Result | Process peak |
|---|---|---:|
| [Packed build](../runs/research/chain-build.json) | Stop at layer 5 of segment 1, then resume through 3 segments | [0.63 GB](../runs/research/chain-stop.time) and [1.10 GB](../runs/research/chain-build.time) |
| [Reopened reader](../runs/research/chain-probe.json) | Three prompts, four predictions each | [1.15 GB](../runs/research/chain-probe.time) |
| [Chained reference](../runs/research/chain-tail.json) | Start with [stock at 1,024](../runs/research/stock-1024.json), verify [through 2,048](../runs/research/budget-anchored.json), then recompute the next 1,024 positions | [0.74 GB](../runs/research/chain-tail.time) on the last link |
| [Fresh reference](../runs/research/chain-fresh.json) | Start at position zero, both heads together, ordinary cache writes | [0.74 GB](../runs/research/chain-fresh.time) |
| [Stock MLX-LM](../runs/research/chain-stock.json) | Probe at 3,072 before processing one final reserved 512-token block | [3.81 GB](../runs/research/chain-stock.time) |
| [Compare the chain](../runs/research/chain-verify.json) | All 56 K and V digests matched the fresh reference, along with 1,638,912 raw final hidden values from 1,024 new and 43 private rows | [0.15 GB](../runs/research/chain-verify.time) |

- [Check the reports](../experiments/reference_chain.py) against a trusted starting digest. Each link must name its exact predecessor, preserve earlier segment fingerprints and account for every newly computed position. The final stock comparison covers three prompts. It cannot establish agreement for arbitrary input.
- New packed checkpoints record source digests and MLX attention overrides. A change on resume stops the builder. Older steps remain explicitly untracked. The original runtime and weights checks still apply.
- [Negative controls](../experiments/test_reference_chain.py) reject swapped parents, changed historical KV, incomplete implementation records, changed runtime overrides and a corrupted logit fingerprint even when the chosen token stays the same.
- The two-link test ran inside Qwen's original window. The larger [million-token verification](full_reference.md#predictions-after-each-verified-prefix) used a separate staged build. Timing includes repeated model and file setup. The small test did not show a speedup.

### Repeat the chain

Use the earlier 2,048-token reports as the first link. To regenerate that link locally, replace all three paths together with the matching outputs from [the budgeted example](#reproduce). The final reference gets one extra block so the stock test probes exactly after 3,072 tokens.

```bash
mkdir -p results
dir=results/chain
build=results/chain-build.json
probe=results/chain-probe.json
base=runs/research
args=(--native "$base/segment-reference.json" --tokens 3072 --segment 1024
      --checkpoint-layers 4 --resume --directory "$dir" --out "$build")
python experiments/segmented_dense.py "${args[@]}" --layer-budget 5
python experiments/segmented_dense.py "${args[@]}"
python experiments/packed_probe.py --directory "$dir" --build "$build" --after --out "$probe"
python experiments/streamed_reference.py --build "$build" --probe "$probe" --directory "$dir" \
  --anchor "$base/budget-anchored.json" --direct --checkpoint results/tail-state --out results/tail.json
python experiments/streamed_reference.py --build "$build" --probe "$probe" \
  --checkpoint results/fresh-state --out results/fresh.json
python experiments/dense_reference.py --tokens 3584 --steps 4 --out results/stock.json
python experiments/reference_chain.py --root "$base/stock-1024.json" \
  --root-sha256 480162f1ad1665fba756658e00efbdf4eca56dbf6e33e8fbac361662a93b73f0 \
  --link "$base/budget-anchored.json" "$base/budget-check.json" "$base/budget-probe.json" \
  --link results/tail.json "$build" "$probe" \
  --fresh results/fresh.json results/fresh-state/hidden-28.bf16 \
  --stock results/stock.json --out results/chain-verify.json
```

## What survives a full disk read?

The [CPU readback](../runs/research/readback-786432.json) decoded **16.92 GB** of packed KV to **22.55 GB** of BF16 data in chunks. It checked all **336** cumulative K and V fingerprints across 28 layers and six segment ends. The [process](../runs/research/readback-786432.time) peaked at **0.30 GB** and took 54.62 s. No model ran in this step.

At [917,504 tokens](scaling.md#extending-to-917504), the [same readback](../runs/research/readback-917504.json) decoded **19.74 GB** to **26.31 GB**. It verified **392/392** fingerprints (7 checkpoints × 28 layers × keys and values) in 146.67 s. [Wall time was 149.35 s](../runs/research/readback-917504.time) including setup, with **0.33 GB** peak process memory.

| Compared against | What matched |
|---|---|
| Packed builder | Every saved cumulative fingerprint through 917,504 |
| [Stock control](../runs/overnight/native-reference.json) | All 28 KV layers at 131,072 |
| [Separate extension](../runs/overnight/extension-control.json) | All 117,440,512 appended bytes by digest over the next 4,096 positions |
| [Wide projection](../runs/overnight/aligned-full.json) | Both KV heads of layer 1 at 131,072 and 524,288 |
| [Million-token run](../runs/overnight/million-build.json) | Normalized hidden and vocabulary fingerprints at all seven block ends |

[The checker](../experiments/history_readback.py) reads each packed file once. It hashes the first head in order and saves a running hash at every boundary. It feeds the second head to each applicable hash. The extension control uses a separate hash over **only the appended rows**. A storage match does not independently verify the builder's attention arithmetic or the longer queries.

Run this at the current build length before appending any more segments. Both lengths use the full Python tape. Set `n=786432` to check the earlier checkpoint.

```bash
old=runs/overnight
n=917504
python experiments/history_readback.py --directory results/long --build "results/seg-$n.json" \
  --native "$old/native-reference.json" --staged "$old/million-build.json" \
  --first "$old/aligned-full.json" --base "$old/staged-native.json" \
  --extension "$old/extension-control.json" --out "results/readback-$n.json"
```

## Checking a sealed prefix during a long build

The [CPU readback at 1,179,648 tokens](../runs/research/readback-1179648.json) checked the first nine completed segments while the tenth was still running. It decoded **25.38 GB** of packed files into **33.82 GB** of K/V data in 112.73 seconds. The [checker process](../runs/research/readback-1179648.time) peaked at 0.33 GB.

| Comparison | Result |
|---|---|
| Stored K/V against the builder's fingerprints at all nine segment ends | 504/504 matched, covering 28 layers and both tensors |
| First 1,048,576 positions against the [separate full-width build](../runs/overnight/million-build.json) | 56/56 K/V digests and eight boundary records matched |
| Next 131,072 positions against a [separate extension](../runs/overnight/million-extension.json) | 56/56 digests for the appended K/V alone matched, covering 3,758,096,384 decoded bytes |
| Final block at 1,179,648 | Digests matched for 786,432 normalized hidden values and 151,936 logits. Both greedy IDs were 25. |

The 504 checks test storage integrity. Independent comparisons use the full-width build as the anchor and hash the extension separately in head order. The last block supplies one prediction. The [12 predictions after a full prefix](full_reference.md#predictions-after-each-verified-prefix) require a separate decoder test.

[The reader](../experiments/sealed_readback.py) uses the completed entries in a single checkpoint journal. It ignores work in progress and links the existing immutable files into a temporary directory. It leaves the builder's active manifest alone. The report's build and manifest hashes refer to that temporary view. Run any time after the ninth segment is sealed, with the full 4M Python tape and original controls.

```bash
/usr/bin/time -lo results/readback-1179648.time python experiments/sealed_readback.py \
  --directory results/long --through 1179648 --out results/readback-1179648.json
```

## Can we verify the archive and answer in one pass?

**At 262,144 tokens the first prediction took 12.92 s instead of 15.97 s on average.** The [joined reader](../experiments/first_reply.py) cut logical packed reads by two thirds. It also checked all **14,680,064** bytes of the regenerated final 512 positions against the stored K and V across all 28 layers.

| History | Separate checks, then prompt | Joined checks and prompt | Packed bytes to first prediction | Whole-process peak |
|---|---:|---:|---:|---:|
| [3,072 tokens](../runs/research/first-3072.json) | 1.38, 1.94 s | 1.46, 1.26 s | 198 → 66 MB | [0.88 GB](../runs/research/first-3072.time) |
| [262,144 tokens](../runs/research/first-262144.json) | 16.20, 15.75 s | 12.93, 12.91 s | 16.92 → 5.64 GB | [1.48 GB](../runs/research/first-262144.time) |

- Both readers used the same four file workers, prefetched heads, staged decoder weights and prompt 0. We ran separate, joined, joined, separate. File caching and other workloads were uncontrolled. Treat the **19%** improvement at 262K as a pilot.
- Timing starts at opening the packed manifest. Shared setup took another 2.95 s at 3K and 3.22 s at 262K for token recovery, model identity, codec and loading the output head. Logical reads count compressed payloads. Actual SSD traffic may differ.
- Separate mode checks file hashes, replays the final block, then runs the prompt. Joined mode hashes and decodes the same bytes, computes the prompt with all historical rows, then checks the replay branch with its shorter prefix. It releases a prediction only after every check passes. Each subsequent generated token still reads the entire packed prefix.
- Predictions, normalized hidden-state digests and all 151,936 final logits per step matched [two saved steps at 3K](../runs/research/chain-probe.json) and [one at 262K](../runs/research/probe-262144-after.json). This reuses the histories from the [stock comparison](#can-a-chain-of-checks-reproduce-a-fresh-run) and [independent 262K check](extended_cache.md#independent-check). The longer run extrapolates the original RoPE settings beyond 131,072. It adds no new independent context length or answer-quality evidence.

### Reproduce the joined reader

Use the matching local build and probe from the 3K control above or the [262K experiment](extended_cache.md). Both commands use the same default ABBA order.

```bash
python experiments/first_reply.py --directory "$dir" --build "$build" --reference "$probe" \
  --steps 2 --out results/first-3072.json

# After setting dir, build and probe to the 262K run
python experiments/first_reply.py --directory "$dir" --build "$build" --reference "$probe" \
  --extrapolate --out results/first-262144.json
```

## Can three independent prompts share four reads?

**Yes. After 262,144 input tokens, three four-token answers shared 22.56 GB of packed reads.** Generating those answers separately read [67.69 GB](../runs/research/probe-262144-after.json) across three queries, excluding the earlier open and replay. The shared run included both checks.

| History | Reference matches per order | Packed reads per batch | Forward / reverse batch time | Process peak |
|---|---:|---:|---:|---:|
| [2,048 tokens](../runs/research/joined-2048.json) | [12/12](../runs/research/audit-2048.json) | 176.3 MB | 77.27 / 83.72 s | [0.88 GB](../runs/research/joined-2048.time) |
| [262,144 tokens](../runs/research/joined-262144.json) | [12/12](../runs/research/audit-262144.json) | 22.56 GB | 177.02 / 180.02 s | [1.46 GB](../runs/research/joined-262144.time) |

- **Isolation** · The [batch decoder](../experiments/joined_batch.py) loads each historical KV head once per generation step. Each prompt has its own 28-layer suffix cache, causal mask, positions and next token. We reversed prompt order on a fresh open, then compared both orders before reading the independent reference.
- **Checks** · The first scan verifies the packed bytes and replays the last 512 historical rows after the three prompts. All 14,680,064 regenerated KV bytes matched. All 12 greedy IDs and all hidden and logit fingerprints matched the full-width audit. At 262K we kept the original rotary settings and explicitly extrapolated beyond the configured 131,072 positions.
- **Limits** · Logical reads count compressed bytes passed to the decoder. The larger test still stores 5.64 GB of packed KV on disk. The GPU was shared with a long build and a reader test. Timings exclude 5.26 s and 6.56 s of shared setup respectively. This establishes lower read volume for concurrent questions. A single request still requires four full scans for four predictions.

Use the [2K control](full_reference.md) and [262K build and audit](extended_cache.md) before extending either archive.

```bash
/usr/bin/time -lo results/joined-2048.time python experiments/joined_batch.py \
  --directory results/segment-smoke --build results/segment-smoke.json \
  --audit results/audit-2048.json --out results/joined-2048.json
/usr/bin/time -lo results/joined-262144.time python experiments/joined_batch.py \
  --directory results/long --build results/seg-262144.json --extrapolate \
  --audit results/audit-262144.json --out results/joined-262144.json
```

## Can a previous reply save a scan?

**Both live batches still needed four reads.** The [proposal experiment](../experiments/verified_tree.py) uses the first request's completed reply as a draft for two new questions sharing its prefix. No external model or training is involved.

| History | Accepted per request, out of 3 each | Matched target steps | Reads for the pair | Time for the pair | Peak process |
|---|---|---:|---:|---:|---:|
| [262,144](../runs/research/tree-262144.json) | 3 and 0 | 8/8 | 22.56 GB | 146.55 s | [1.42 GB](../runs/research/tree-262144.time) |
| [917,504](../runs/research/tree-917504.json) | 0 and 2 | 8/8 | 78.97 GB | 355.49 s | [2.35 GB](../runs/research/tree-917504.time) |

- **Method** · Generate a four-token reply to prompt 0. Start at each of its four tokens and wrap around to suggest up to three consecutive IDs. Share identical paths. For each of prompts 1 and 2, compute the scores at every node with Qwen's original shapes, causal mask, absolute position and a private suffix. Only the model's greedy choice can extend a path. Resume ordinary decoding from the last verified prediction if it leaves the tree.
- **Reference** · At 262K, the warm request and both targets matched all 12 token IDs, hidden and logit digests from the [independent full-width audit](../runs/research/audit-262144.json). We had seen those predictions before. We fixed the code before the 917K trial. There, a fresh direct decoder using **the same archive** reproduced all eight target predictions and digests. This second check cannot detect an error common to both builders or readers.
- **Cost** · A single miss at the root for either target keeps the batch at four scans. The longer run evaluated 30 prompt or continuation states for the two targets versus eight directly. The direct batch took **239.42 s**, including a replay of the final 512 input rows. The GPU was shared with other experiments. This timing is a single observation.
- **Accounting** · The table starts after the first request. Prompt 0 cost four additional scans and 73.18 s at 262K or 134.95 s at 917K. Including it, the methods read 45.12 GB and 157.93 GB respectively before any separate controls. Those are logical payloads. Both lengths extrapolate Qwen's original positions beyond 131,072.
- **Trace check** · [Simulating the same acceptance rule](../experiments/proposal_coverage.py) on [six saved traces](../runs/research/proposal-coverage.json) gives two reads at 524,288 and 786,432 positions, four at the other lengths. Only the two rows above ran the new decoder. A simulated reduction in reads establishes no time saving.

Run before extending each [packed build](scaling.md). Supply the independent audit at 262K. With no audit at 917K the script automatically compares against a fresh direct decode. The last command uses published traces only.

```bash
/usr/bin/time -lo results/tree-262144.time python experiments/verified_tree.py \
  --directory results/long --build results/seg-262144.json --extrapolate \
  --audit results/audit-262144.json --out results/tree-262144.json
/usr/bin/time -lo results/tree-917504.time python experiments/verified_tree.py \
  --directory results/long --build results/seg-917504.json --extrapolate \
  --out results/tree-917504.json
python experiments/proposal_coverage.py runs/research/{probe-2048-after,probe-131072-after,tree-262144,probe-524288-after,probe-786432-after,tree-917504}.json \
  --out results/proposal-coverage.json
```

## Can the prompt choose a better draft?

**The 2,048-token control used six archive scans for twelve predictions.** Each of three requests ran separately. The [guided decoder](../experiments/guided_draft.py) read 264,413,592 bytes of packed KV. A separate full scan per prediction would require twice that. These are logical reads, excluding model weights. Operating system caching can reduce physical disk traffic.

| [Short control](../runs/research/guided-smoke.json) | Result |
|---|---:|
| Rows retained per KV head for drafting | 256 of 2,048 |
| Draft proposals accepted | 6/6 |
| Full hidden and logit records matching the [independent control](../runs/research/audit-2048.json) | 12/12 |
| Logit values covered by matching digests | 1,823,232 |
| Time per four-token request, shared machine | 70–93 s |
| [Peak process memory](../runs/research/guided-smoke.time) | 0.83 GB |

- **First scan** · Compute the first prediction using all historical rows. For each layer and KV head, average the six final prompt query vectors, rank historical keys by their dot product and copy the highest-ranked K and V rows in position order. They keep their original rotary phases.
- **Draft** · Use those rows plus the exact prompt tail to suggest two more tokens. The verifier always starts from the full decoder’s last accepted token.
- **Verify** · Read each complete KV head once. Run each candidate with the normal single-token attention shape. Keep matching predictions through the first correction, then discard all KV states computed from rejected inputs. Repeat until four predictions are ready.
- **Limit** · This is a read count result. Weight loads, proposal work and verification still take time. All three requests accepted every draft. Unit tests separately force a failed first or second guess.

Sparse KV drafts have prior work in [MagicDec](https://arxiv.org/abs/2408.11049) and [Vegas](https://arxiv.org/abs/2602.07223). Our implementation scores each KV head separately during the initial prompt and freezes those rows for the request. It does an extra matrix product and uses stock MLX attention for verification.

After [building and auditing the short archive](full_reference.md#reproduce), run the following.

```bash
/usr/bin/time -lo results/guided-smoke.time python experiments/guided_draft.py \
  --directory results/segment-smoke --build results/segment-smoke.json \
  --audit results/audit-2048.json --rows 256 --out results/guided-smoke.json
```

### Does the saving survive at 262,144 tokens?

**Eight complete scans instead of twelve** for three separate questions. All 12 hidden and logit records matched the [independent full-width run](../runs/research/audit-262144.json), including after both first guesses failed on questions 1 and 2. Peak process memory was [1.71 GB](../runs/research/guided-262144.time). This configuration extrapolates positions past Qwen's native limit.

| [Request](../runs/research/guided-262144.json) | Accepted / proposed | Scans | Selection included in first step | First prediction | Four predictions |
|---|---:|---:|---:|---:|---:|
| 1 | 1/3 | 3 | 2.25 s | 17.35 s | 57.93 s |
| 2 | 1/3 | 3 | 2.27 s | 17.53 s | 63.06 s |
| 3 | 2/2 | 2 | 1.68 s | 25.20 s | 49.89 s |

- Each draft held 8,192 rows per KV head, 234.88 MB total besides the prompt tail. The candidate read 45.12 GB of packed KV across the three requests. One scan per prediction would read 67.69 GB. The [batched control](#can-three-independent-prompts-share-four-reads) needs just 22.56 GB when all three prompts arrive together.
- The first two greedy continuations were identical. Time varied under concurrent model workloads. The table covers a completed process after an earlier attempt yielded to memory pressure. It shows no established wall-clock speedup.
- To reproduce, keep the segmented archive at 262,144 and its independent audit. Use the same immutable files for every prompt.

```bash
/usr/bin/time -lo results/guided-262144.time python experiments/guided_draft.py \
  --directory results/long --build results/seg-262144.json --extrapolate \
  --audit results/audit-262144.json --rows 8192 --out results/guided-262144.json
```

### Can a new prompt sustain the saving?

**Seven complete reads for 16 consecutive predictions.** The [run](../runs/research/continuation-262144.json) used a 37-token source prompt sampled with a fixed seed from beyond the 262,144-token prefix. The answers were repetitive, with five distinct token IDs. One request cannot establish a typical acceptance rate.

| Measurement | Result |
|---|---:|
| Guesses accepted | 9/15 |
| Verified predictions per scan | 2.29 |
| Logical KV bytes, one scan per step | 90.25 GB |
| Logical KV bytes with drafts | **39.48 GB** |
| Steps matching the independent decoder | **16/16** |
| Logits and hidden values covered by matching digests | 2,430,976 and 79,872 |
| Candidate time, including first prediction | 228.91 s |
| First prediction, including 5.93 s of selection | 24.71 s |
| [Peak process footprint](../runs/research/continuation-262144.time) | 1.63 GB |

- **Control** · After generation, the [checker](../experiments/guided_continuation.py) verifies the stored KV against a full-width audit from position zero. For each prediction it feeds the original prompt and every prior greedy choice to the stock decoder, keeping each generated input at width one. The first prediction depends only on the prompt. By induction, agreement at every step verifies the greedy continuation. A mismatch fails the run.
- **Accounting** · The independent check adds 46.66 seconds and two separate reads of 5.64 GB each for file validation and decoding. It receives the candidate sequence after generation. Its time cannot be used as a generation baseline. No full-history model replay took place during the request.
- **Limits** · Other jobs shared the machine. Staging weights, scoring drafts and checking candidates have substantial costs. The latency goal remains open. This test uses an available full-width reference and a longer source tape for the unseen prompt. The runner accepts prefixes up to 1,048,576 positions.

```bash
/usr/bin/time -lo results/continuation-262144.time python experiments/guided_continuation.py \
  --directory results/long --build results/seg-262144.json --extrapolate \
  --audit results/audit-262144.json --rows 8192 --steps 16 --lookahead 3 \
  --out results/continuation-262144.json
```

### Use a staged control for a longer continuation

The [continuation runner](../experiments/guided_continuation.py) accepts a [pinned independent 1M build](full_reference.md#two-independent-builds-at-1048576-tokens). It checks the stock parent, all segment endings, the suffix replay and all 56 layer fingerprints before generating. The new prompt starts at token offset 2,907,502 on the longer tape. Only those 37 prompt IDs are appended to the 1M history. The final verification reopens the archive, checks its decoded K and V against the independent build, and runs the original two-head decoder on the prompt and each earlier prediction.

Run before extending the 1M checkpoint. Supply the same reports used in the [prefix check](full_reference.md#run-the-checks).

```bash
/usr/bin/time -lo results/continuation-1048576.time python experiments/guided_continuation.py \
  --directory results/long --build results/seg-1048576.json --extrapolate \
  --audit runs/overnight/million-build.json --native runs/overnight/native-reference.json \
  --control-sha256 e2b9477574da862f825549bbaa9d0edadbeef2e8aa7e0a99d0981786124b6b84 \
  --probe results/probe-1048576-after.json --rows 8192 --steps 16 --lookahead 3 \
  --out results/continuation-1048576.json
```

## Can the decoder run all 28 layers with 4M-sized buffers?

**Yes, on repeated KV.** The [test process](../runs/research/capacity-4m.time) peaked at **3.00 GB**. This measures whether the buffers fit. Only the [first layer](first_layer.md#can-both-heads-fit-at-4m) has been independently verified with the real 4M input at that length.

| [One synthetic request](../runs/research/capacity-4m.json) | Measured |
|---|---:|
| Distinct input positions / positions after repetition | 1,048,576 / 4,194,304 |
| Decoder layers / generated steps | 28 / 2 |
| Open and validate the 1M cache | 12.98 s |
| First prediction after setup, 13-token prompt | 43.84 s |
| Additional time for the second prediction | 23.92 s |
| Reading and unpacking KV across both steps | 41.49 s of 67.76 s |
| Logical compressed / decoded data across both steps | 180.50 GB / 240.52 GB |
| Peak MLX allocation / process footprint | 2.71 GB / 3.00 GB |

This single request measures neither sustained throughput nor the median across the three standard prompts. The timing includes loading staged weights. Other processes shared the Mac.

The [capacity test](../experiments/reader_capacity.py) reuses the [verified 1M build](full_reference.md#two-independent-builds-at-1048576-tokens). It can run while a longer history is being built if it has its own immutable copy of the 1M manifest and all referenced files. Run it before extending the 1M directory when reproducing from scratch.

- **Synthetic input** · At each layer, fill one head's two BF16 buffers by rereading its 1M keys and values four times. These rows repeat old rotary positions and hidden states. No coherent four-million-token input produced this KV. This exercise cannot test fidelity or answer quality.
- **Work** · Use the split reader with staged weights, four file workers, the macOS uncached-read hint and no read-ahead. Append the first standard prompt and generate two steps. Check that both heads of all 28 layers were requested in order on each step, and that logical packed and decoded byte counts match.
- **Accounting** · The file set is 22.56 GB, with 90.25 GB of logical reads per step. The test records the opening cost, first prediction time, total time and time spent loading and unpacking KV. File reuse can affect caching. This does not predict the speed of a cold, distinct 90 GB archive.

```bash
/usr/bin/time -lo results/capacity-4m.time python experiments/reader_capacity.py \
  --directory results/long --build results/seg-1048576.json \
  --control results/prefix-audit-1048576.json --extrapolate --out results/capacity-4m.json
```

## Can smaller query groups speed up the initial pass?

**The outputs matched, but the median fell by only 0.57%.** At 1,048,576 tokens, [all 3,932,160 BF16 outputs](../runs/research/retile-small.json) in the tested first-layer region matched across the two KV heads. Median time per head for the 2,560 query positions was **2.144 s** at width 512 and **2.132 s** at width 320. Both causal checks passed. The [process peak](../runs/research/retile-small.time) was 1.87 GB.

The GPU was shared with other work, including the main build during part of the test. The small timing difference could be noise. Keep 512 for the long run.

The [tile experiment](../experiments/retile_attention.py) also accepts `--width 320`. Compare eight calls of 320 with five calls of 512 over the same 2,560 positions. Keep the projections at 512 rows. Require identical BF16 outputs and causal perturbation checks on both heads. A reduction of at least 10% in median time would justify testing full layers separately. This test leaves the active builder unchanged.

```bash
/usr/bin/time -lo results/retile-small.time python experiments/retile_attention.py \
  --control runs/overnight/million-build.json --width 320 \
  --extrapolate --out results/retile-small.json
```

### Can the archive draft the next tokens?

**Only three of 48 simulated scans were saved.** We tried copying tokens from the most recent occurrence of the longest matching suffix in the archived prefix. The target was the [full-attention decoder's greedy continuation](full_reference.md#predictions-after-each-verified-prefix). This is different from asking what the file originally contained.

| [Trace replay](../runs/research/archive-proposal.json) | Proposals with at least one token | IDs proposed | IDs accepted | Simulated scans / 12 |
|---|---:|---:|---:|---:|
| 262,144 | 9 | 18 | 0 | 12 |
| 524,288 | 8 | 17 | 1 | 11 |
| 786,432 | 7 | 16 | 2 | 10 |
| 1,048,576 | 9 | 18 | 0 | 12 |

- [The policy](../experiments/archive_proposal.py) sees the prompt and committed reply tokens. It matches up to 16 IDs against the prefix and suggests up to three following tokens. It stops accepting at the first mismatch and uses the target's next token for the correction or bonus. No match can reach beyond the stored prefix.
- The same three short prompts run at all four lengths. Each has four greedy output tokens. The simulation assumes a whole proposal can be checked in one scan with unchanged logits. It measures neither latency nor the numerical effects of batched verification.
- A separate [12-prompt control](../runs/research/page-holdout.json) matched 0/12 first choices and 0/12 second choices. The second input used the original source token. Only one of those inputs matched the first greedy choice, so these are separate checks.

```bash
python experiments/archive_proposal.py --tape results/long/history.qbc \
  --out results/archive-proposal.json
```
