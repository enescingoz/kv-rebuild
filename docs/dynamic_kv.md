# Dynamic KV retrieval with full-attention verification

**2,097,152 tokens · 160/160 predictions matched · 4.81 GB peak · 0.472 verified tokens/s median on four prompts**

The reader uses real historical keys and values to propose tokens during generation. Qwen checks each proposal against the entire prefix before releasing any text. The [tiled verifier](#keeping-verification-under-5-gb) used five full scans for 32 predictions on the 2M code test. The other four prompts took four to eight scans. All five hit early stop tokens. **Interactive generation remains open.**

[Live retrieval under 5 GB](live_verification.md) · The smaller live cache also matched 160/160 positions. It refreshed rows during generation at 4.88 GB peak.

## Original reader on an M5 MacBook Air

| Prefix | Peak process RAM | Proposals accepted | Full scans | First prediction | Verified tokens/s | Control tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| [65,536](../runs/dynamic/65536.json) | 3.42 GB | 21/27 | 11/32 | 0.63 s | 6.76 | [2.55](../runs/dynamic/65536-control.json) |
| [130,560](../runs/dynamic/130560.json) | 3.45 GB | 21/28 | 11/32 | 0.97 s | 4.62 | [1.53](../runs/dynamic/130560-control.json) |
| [2,097,152](../runs/dynamic/2097152.json) | 4.22 GB | 2/5 | 10/12 | 21.78 s | 0.084 | [0.073](../runs/dynamic/2097152-control.json) |

- **65K and 130K** · One 32-token code continuation per size. Every greedy token and BF16 logit digest matched the separate stock Qwen runs at [65K](../runs/reader/parity-stock-65536.json) and [130K](../runs/reader/parity-stock-130560.json). Each trial used up to three proposals per round.
- **2M** · Three prompts, four predictions each, one proposal per round. All 12 greedy tokens, hidden-state digests and 1,823,232 BF16 logits matched the [two-head reference](../runs/research/audit-2097152.json). It uses the [checked prefix chain](full_reference.md#dense-extensions-beyond-the-1m-anchor). This extrapolates beyond Qwen’s 131,072 positions. Matching the model says nothing about factual answer quality.
- **Timing** · First prediction starts after loading and checksums. Decode speed includes selection, drafting, verification and corrections after token one. The 2M columns show medians across three prompts. The control disables drafting in the same reader. These are single runs and disk caching and temperature can affect timings.
- **Memory** · macOS lifetime peak process footprint in decimal GB, excluding the OS file cache. The [first 2M run](../runs/dynamic/2097152-resident.json) kept all weights loaded and missed the cap at **5.025 GB**. Keeping 20 decoder layers loaded and staging eight brought peak memory down to **4.22 GB**. Both smaller runs kept all weights loaded.

## Where the time goes

1. Open the lossless archive. The first 2M input IDs re-encode to **1.62 MB** from the existing 4M token file. The separate 2M packed BF16 KV occupies **45.12 GB** on disk. Opening and validating the files took 21.33 s.
2. Stream one KV head at a time. For each of 56 layer/head pairs, score two keys per 32-token page against the live query. Keep 32 high-scoring pages, four initial positions and 128 recent positions for the next draft.
3. Draft with those original KV rows and the committed suffix at its original rotary position. Selection changed on both 2M prompts that made a second draft. The reader replaced 743 and 816 of 1,792 selected pages respectively.
4. Check the proposed inputs in causal order, sharing a single disk scan. Release the matching prefix and the full model’s next prediction. Discard all KV derived from rejected guesses.

At 2M, ten passes read **451.24 GB** of logical KV across 12 predictions, down from **541.49 GB**. That is still **37.60 GB per prediction** on average. The three queries took 169.47 s in total with drafting and 196.67 s without it, excluding setup. The [71.87 tokens/s compact reader](compact_reader.md) uses selected text and has a different accuracy tradeoff.

## Use a saved session

Use the 65K session from the reproduction commands below or an [existing BF16 session](fast_reader.md#try-a-saved-session). Run Python with `PYTHONPATH=experiments`. The default selection needs at least 1,216 archived positions. Leave room within the configured context for the prompt and continuation. This experiment generates a fixed number of tokens.

```python
from dynamic_kv import DynamicReader
from experiment import encode
from kv_rebuild import Session

session = Session(mode="exact").open("results/kv-rebuild/65536-265130/session")
reader = DynamicReader(session.archive, session.net, layers=session.net.layers)
ids = encode(session.tok, "The next line of code is")
batches = []
report = reader.generate(ids, steps=16, on_tokens=batches.append)
print(session.tok.decode([token for batch in batches for token in batch]))
```

## Reproduce

Follow the [MLX setup](method.md#reproduce) and run from the repository root. The [short-context trial](fast_reader.md#can-we-keep-full-attention) builds the stock sessions. Skip that first command if the sessions already exist.

```bash
python experiments/resident_trial.py results/kv-rebuild
for n in 65536 130560; do
  python experiments/dynamic_trial.py "results/kv-rebuild/$n-265130/session" "results/dynamic/$n.json"
done
```

For the [verified 2M cache](full_reference.md#run-a-checked-build-with-one-command), stop the existing builder at 2,097,152. The command reads the completed cache without changing it.

```bash
python experiments/dynamic_trial.py results/checked-4m/cache results/dynamic/2097152.json \
  --packed --draft 1 --resident-layers 20
```

Use `--draft 0` with a separate output filename for the control. To repeat the over-budget 2M trial use `--resident-layers 28`. The [trial](../experiments/dynamic_trial.py) compares model outputs with the saved references before writing a report.

```bash
PYTHONPATH=experiments python -m unittest test_dynamic_kv
CHECK_MODEL=1 PYTHONPATH=experiments python -m unittest test_dynamic_kv.DynamicTests
```

The [tests](../experiments/test_dynamic_kv.py) switch the query to select a different key, overwrite the scratch buffer and check the copied values. The model test forces incorrect drafts and checks that the [reader](../experiments/dynamic_kv.py) releases the same tokens as stock Qwen.

### Longer 2M control

The [32-token reference](../runs/dynamic/reference-2097152.json) uses the same code-completion prompt as the 65K and 130K trials. The [stock two-head decoder](../experiments/decode_reference.py) generates one greedy token per scan over the checked prefix. It stores every token ID and the BF16 hidden-state and logit digests. The 32 positions include end-of-text tokens because this is a fixed-length numerical test. Qwen’s continuation was fragmented and did not implement the requested sort function.

- **3.02 GB** peak process memory · **1,443.97 GB** of logical packed KV reads
- **20.72 s** setup · **12.69 s** to first prediction after setup · **348.37 s** for 32 predictions including the first
- **0.092 tokens/s** for predictions 2–32. This run used four file workers and a macOS cache hint. The three short prompts above use a different file reader.

```bash
python experiments/decode_reference.py results/checked-4m/cache results/dynamic/reference-2097152.json
PYTHONPATH=experiments python -m unittest test_decode_reference
```

### Can one scan verify two alternative guesses?

[Branch verification](../experiments/branch_verify.py) ranks individual keys using the last committed input. For each KV head it copies 4,096 original rows into the draft cache, including the first and latest 64. At 2M it chooses at most one interior row per 16-position interval. Two guesses share one full scan. Each candidate has its own causal suffix. Only the path chosen by the full decoder can affect later tokens.

| Prefix | Exact predictions | Scans | Peak RAM | Generation |
|---|---:|---:|---:|---:|
| [65,536](../runs/dynamic/branch-65536.json) | 32/32 | 17 | 3.67 GB | 4.91 tokens/s |
| [130,560](../runs/dynamic/branch-130560.json) | 32/32 | 17 | 3.74 GB | 2.82 tokens/s |
| [2,097,152](../runs/dynamic/branch-2097152.json) | 32/32 | 23 | 4.21 GB | 0.078 tokens/s |

- All 96 greedy IDs and logit digests matched. All 32 hidden digests also matched at 2M.
- At 2M, the verifier accepted seven first choices and two alternatives. This saved **nine scans** and cut logical KV reads from 45.12 to **32.43 GB per prediction**.
- The run took **419.14 s** versus **348.37 s** for the longer control. Fewer reads did not make this run faster. The readers differ in staging and read-ahead, and disk load varied.

```bash
for n in 65536 130560; do
  python experiments/branch_trial.py "results/kv-rebuild/$n-265130/session" "results/dynamic/branch-$n.json"
done
python experiments/branch_trial.py results/checked-4m/cache results/dynamic/branch-2097152.json --packed --layers 10
CHECK_MODEL=1 PYTHONPATH=experiments python -m unittest test_branch_verify
```

### Checking several candidates together on the M5

**2M · 32/32 verified · 17 scans · 6.27 GB peak · 0.145 tokens/s.** The [grouped reader](../experiments/grouped_verify.py) keeps all 28 decoder layers in memory and reads one KV head while processing another. Its [Metal kernels](../experiments/grouped_metal.py) share loaded keys and values across six query heads and keep the reduction order of single-token MLX calls.

| Same 32-token code task | Full scans | KV read per prediction | Process peak | First token | Verified tokens/s |
|---|---:|---:|---:|---:|---:|
| [65,536](../runs/dynamic/grouped-65536.json) | 12 | 0.70 GB | 4.20 GB | 0.49 s | 5.27 |
| [130,560](../runs/dynamic/grouped-130560.json) | 12 | 1.40 GB | 4.26 GB | 0.88 s | 3.32 |
| [2,097,152](../runs/dynamic/grouped-2097152.json) | 17 | 23.97 GB | 6.27 GB | 13.11 s | 0.145 |

- **Draft** · Keep 12,288 original rows per head, selected using the latest committed query. Check up to seven siblings plus one deeper guess on the leading path. A wrong guess and its descendants cannot enter the next round.
- **Verification** · All 96 greedy IDs and logit digests matched the same references as the two-guess trial. At 2M all 32 hidden digests also matched. Compare with the [one-token MLX reduction](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/scaled_dot_product_attention.cpp). This experimental kernel targets MLX 0.32.5 on the tested M5.
- **Tradeoff** · At 2M the 32 predictions took 227.18 s after 23.39 s of setup. The longest gap between batches was 16.98 s. The wider tree improved this 2M timing and lost to the earlier narrow reader on both shorter inputs. These are individual runs with different resident weights, selection and batch sizes. Disk load varies.

### Short checks at intermediate lengths

Each row uses three prompts of four predictions each. The inputs and reference outputs are fixed by the earlier full-attention experiments. Medians cover three requests per length. The short tests check parity and give a first look at latency. They do not measure sustained generation.

| Prefix | IDs, hidden and logits | Scans | Peak RAM | Median first token | Median tokens/s |
|---|---:|---:|---:|---:|---:|
| [262,144](../runs/dynamic/probes-262144.json) | 12/12 | 8 | 4.37 GB | 1.70 s | 1.155 |
| [524,288](../runs/dynamic/probes-524288.json) | 12/12 | 8 | 4.59 GB | 3.22 s | 0.635 |
| [1,048,576](../runs/dynamic/probes-1048576.json) | 12/12 | 9 | 5.13 GB | 6.38 s | 0.288 |
| [1,572,864](../runs/dynamic/probes-1572864.json) | 12/12 | 8 | 5.68 GB | 10.11 s | 0.192 |
| [2,097,152](../runs/dynamic/probes-2097152.json) | 12/12 | 8 | 6.20 GB | 13.43 s | 0.141 |

[Prefix trial](../experiments/prefix_trial.py) reconstructs the manifest for each checkpoint from the final archive, verifies its checksum, the source tokens and every selected file, then runs the queries. The 2M archive remains read-only. The longest prefix in this table is sixteen times Qwen’s configured context. These outputs test the arithmetic of the extrapolated model.

```bash
# Run after preparing the checked sessions above, with MLX 0.32.5 on an M5.
for n in 65536 130560; do
  python experiments/branch_trial.py "results/kv-rebuild/$n-265130/session" \
    "results/dynamic/grouped-$n.json" --grouped --depth 2 --width 7 --rows 12288
done
cache=results/checked-4m/cache
python experiments/branch_trial.py "$cache" results/dynamic/grouped-2097152.json \
  --packed --grouped --depth 2 --width 7 --rows 12288
for n in 262144 524288 1048576 1572864 2097152; do
  python experiments/prefix_trial.py "$cache" "$n" "results/dynamic/probes-$n.json"
done
CHECK_MODEL=1 PYTHONPATH=experiments python -m unittest test_grouped_verify test_branch_verify test_prefix_trial
```

## Decoding directly from packed KV

The [resident reader](../experiments/fused_resident.py) keeps all historical KV in RAM. Its [Metal kernel](../experiments/fused_metal.py) unpacks BF16 values as attention uses them. It can try up to five tokens copied from an earlier matching phrase. Every candidate sees only its causal past. Only tokens selected by full attention reach the caller.

| Prefix | Stock¹ | Fused, copies off² | Fused, copies on³ | Median with copies | Process peak¹ |
|---|---:|---:|---:|---:|---:|
| [65,536](../runs/dynamic/fused-65536.json) | 18.43 | [17.39–18.38](../runs/dynamic/fused-repeat-65536.json) | 22.82–26.69 | **23.02 tokens/s** | 4.81 GB |
| [130,560](../runs/dynamic/fused-130560.json) | 8.43 | [10.01–10.63](../runs/dynamic/fused-repeat-130560.json) | 12.29–21.61 | **15.89 tokens/s** | 6.79 GB |

- **Scope** · One 256-token code continuation per prefix. Speeds count tokens 2–256, including rejected guesses and score hashing. The fixed-length test continues through stop tokens. The API also accepts stop IDs.
- **Runs** · ¹ One [stock trial](fast_reader.md#can-we-keep-full-attention) and one full fused suite per size. Peak is for the fused suite. ² Two serial runs. ³ The suite and two repeats with copies. All reuse a prepared session. Machine load and sustained speed varied.
- **Checks** · All 512 generated IDs and BF16 logit digests matched stock. The same checks passed on all eight repeats. Another 208 first-token controls matched using the stock prompt path. These controls measure agreement, not answer quality.
- **Speed limits** · The full suite accepted 126 and 165 copied tokens, respectively. Only 66 of 253 four-token sequences were distinct at 130K. That makes guessing easier. The longest gaps between verified batches in the suite were 228 and 221 ms.
- **Memory** · 65K used 28 packed layers (1.42 GB of KV). 130K used 20 packed and eight raw layers (3.09 GB). Setup took 2.91 and 4.05 s. The first prediction then took 248 and 453 ms. There were zero additional archive reads. The entire prefix still participates in attention.
- **Limit** · Measured on M5 with MLX 0.32.5. This opt-in path uses the native 131,072-position limit with up to 512 new input positions. The 2M disk reader remains separate.

Use the two sessions from the [resident trial](fast_reader.md#can-we-keep-full-attention). Run each process separately from the project root.

```bash
for n in 65536 130560; do
  session="results/kv-rebuild/$n-265130/session"
  layers=28
  if [ "$n" = 130560 ]; then layers=20; fi
  python experiments/fused_trial.py "$session" "results/dynamic/fused-$n.json" --packed-layers "$layers"
  python experiments/fused_repeat.py "$session" "$n" "results/dynamic/fused-repeat-$n.json"
done
CHECK_MODEL=1 PYTHONPATH=experiments python -m unittest test_fused_resident test_fused_results
```

### Four prompts inside Qwen’s context window

The [paired test](../experiments/fused_extended.py) uses the same **four questions** as the [2M test](live_verification.md#a-longer-check-on-four-prompts) on different histories. The table reports median tokens/s after the first prediction on the three newer prompts. The original code prompt is an independent check against the earlier 256-token run.

| Prefix | Stock | Copy up to 5 | Adaptive, up to 12 | Stock / paired process peak |
|---|---:|---:|---:|---:|
| 65,536 | [16.49](../runs/dynamic/within-stock-65536.json) | 17.11 | [**19.90**](../runs/dynamic/within-paired-65536.json) | 5.55 / 5.25 GB |
| 130,560 | [10.83](../runs/dynamic/within-stock-130560.json) | 8.78 | [**12.78**](../runs/dynamic/within-paired-130560.json) | 7.54 / 6.92 GB |

- **512/512** greedy tokens and BF16 logit digests matched stock for each proposal policy. Each run checked 64 positions per prompt, with zero historical KV reads from disk after setup for the paired reader.
- **Adaptive proposals** shorten guesses after weak matches and extend repeated or evenly spaced token IDs. Full attention verifies every release. Qwen began both sets of answers with a correct clamp, filename and number sequence, then sometimes continued with unrelated text.
- **Tradeoff** · The largest gain came on the number sequence. The longest gap between releases rose from 0.22 to 0.70 s at 65K and from 0.33 to 0.48 s at 130K. One trial per setting, alternating the two proposal policies. Setup and first predictions are excluded from generation speed.
- **RAM** · Both policies share the same resident session with 0 packed layers at 65K and 9 at 130K. The 2M reader streams from disk and has different costs.

```bash
for n in 65536 130560; do
  session="results/kv-rebuild/$n-265130/session"
  out="results/dynamic/within-$n"
  layers=0
  if [ "$n" = 130560 ]; then layers=9; fi
  python experiments/fused_extended.py "$session" "$out-stock.json"
  python experiments/fused_extended.py "$session" "$out-paired.json" --control "$out-stock.json" --packed-layers "$layers"
done
```

## Checking longer paths per disk read

At **2,097,152 tokens**, the [priority reader](../experiments/priority_verify.py) cut the number of full scans for the 32-token code test from **17 to 8**. Each scan reads the entire 45.12 GB packed prefix. Reusing it across several candidate paths saved reads without changing the verified result.

| Run on the same 2M code prompt | Full scans | KV read per prediction¹ | Peak RAM | First prediction² | Verified tokens/s |
|---|---:|---:|---:|---:|---:|
| [Stock two-head control](../runs/dynamic/reference-2097152.json) | 32 | 45.12 GB | 3.02 GB | 12.69 s | 0.092 |
| [Grouped proposals](../runs/dynamic/grouped-2097152.json) | 17 | 23.97 GB | 6.27 GB | 13.11 s | 0.145 |
| [Priority pilot](../runs/dynamic/priority-pilot-2097152.json) | 8 | 11.28 GB | 6.67 GB | 27.02 s | 0.497 |
| [Priority repeat](../runs/dynamic/priority-2097152.json) | 8 | 11.28 GB | 6.62 GB | 30.56 s | 0.329 |

- ¹ Logical reads include the first scan. They exclude checking the archive at open. Peak is the macOS process footprint, excluding the OS file cache.
- ² After opening the model and archive. The repeat took 20.93 s to open and 124.89 s to generate 32 tokens. Speed counts the 31 tokens after the first, including drafts, rejections and full verification.
- The two priority runs selected the same draft rows and built identical trees. Each matched every BF16 hidden and logit digest from the separate full-width decoder. Wall time varied. Verified output still arrives in bursts.
- Small controls with the same algorithm matched all 32 IDs and logit digests at [65K](../runs/dynamic/priority-65536.json) and [130K](../runs/dynamic/priority-130560.json). The resident reader above is faster at those sizes.

### How the proposals work

1. Run the new prompt against full KV. [Sample historical rows](../experiments/priority_cache.py) for the draft using the last eight prompt queries and two shifted copies. Keep 64 positions at each end. Weight the other samples to account for how likely they were to be selected.
2. At each round, load both full KV heads of the first layer. Keep these in the two existing read buffers while proposing up to 12 candidate nodes. Deeper draft layers use the sample. The first layer uses the complete history.
3. Reuse those first-layer buffers to start full verification. Every candidate has its own causal tail. The full decoder chooses which path to release and supplies a correction at the first disagreement. Discard all other tails.

The samples guide proposals only. The full KV remains on disk. The branch priorities use a temperature of 0.6 over three possible children. Released tokens always use the full model's greedy choice.

### Four more prompts at 2M

The [separate control](../runs/dynamic/continuations-2097152.json) ran unmodified two-head Qwen blocks on four independent suffixes. Only the history read was shared. The first four predictions on the three existing prompts also matched the [earlier audit](../runs/research/audit-2097152.json). The [priority reader](../runs/dynamic/priority-boundary-2097152.json) then generated each continuation separately.

| Prompt | Matches | Full scans | First token | Verified tokens/s | First stop token |
|---|---:|---:|---:|---:|---:|
| Summarize the recent function | 32/32 | 9 | 32.31 s | 0.284 | 9 |
| Name the import | 32/32 | 9 | 33.35 s | 0.286 | 1 |
| Continue the program | 32/32 | 8 | 33.45 s | 0.329 | 14 |
| Continue a sequence of months | 32/32 | 9 | 33.76 s | 0.287 | 2 |

- **160/160** verified positions across the code test and these four prompts. Each matched the greedy ID and the BF16 hidden and logit digests. This includes 24,309,760 logits.
- **6.62 GB** peak for the four-prompt run. Median first token was 33.40 s after a shared 20.89 s setup. Median generation was 0.287 tokens/s. The longest gap between verified batches was 14.92 s.
- **Quality limit** · We continued for 32 tokens even after stop tokens to check arithmetic. A normal client would have received no answer to the import question. This prefix extends beyond the model’s configured 131,072 positions.

<details>
<summary>Reproduce and check the priority reader</summary>

Use the [checked 2M cache](full_reference.md) and the two [native-length sessions](fast_reader.md#can-we-keep-full-attention). The verification runs read hundreds of GB from the existing files. All reports go to new paths. The two reference commands run separately from the reader.

```bash
cache=results/checked-4m/cache
out=results/dynamic/priority
python experiments/decode_reference.py "$cache" "$out/code-control.json"
python experiments/continuation_reference.py "$cache" "$out/boundary-control.json"
for n in 65536 130560; do
  python experiments/priority_trial.py "results/kv-rebuild/$n-265130/session" "$n" "$out/$n.json"
done
python experiments/priority_trial.py "$cache" 2097152 "$out/code.json" --control "$out/code-control.json"
python experiments/priority_trial.py "$cache" 2097152 "$out/boundary.json" --boundary --control "$out/boundary-control.json"
CHECK_MODEL=1 PYTHONPATH=experiments python -m unittest test_priority_verify test_priority_results
```

</details>

## Verifying one segment at a time

The [segmented reader](../experiments/segment_verify.py) matched **160/160 greedy IDs** and every BF16 hidden and logit digest on the same five 2M prompts. This is a timing study on known prompts. All five produced early stop tokens. We continued to 32 positions to check the arithmetic.

| 2M prompt | Full scans including prompt | Logical GB per prediction | First token | Verified tokens/s |
|---|---:|---:|---:|---:|
| [Code](../runs/dynamic/segments-2097152.json) | 5 | 7.05 | 30.27 s | 0.569 |
| [Summarize the function](../runs/dynamic/segments-boundary-2097152.json) | 7 | 9.87 | 33.79 s | 0.331 |
| Name the import | 8 | 11.28 | 33.57 s | 0.307 |
| Continue the program | 4 | 5.64 | 33.94 s | 0.658 |
| Continue a sequence of months | 5 | 7.05 | 33.08 s | 0.497 |

- **Code** · 4.88 GB peak process footprint. Setup took 20.47 s and the request took 84.81 s. The four verification rounds released 10, 13, 6 and 2 tokens after the first prediction.
- **Four more prompts** · 5.26 GB peak in one process, above the 5 GB target. Shared setup took 20.81 s. Median generation rose from 0.287 to 0.414 tokens/s. The longest pause between releases was 16.71 s.
- **Accounting** · Each request generated its own candidates before opening the reference answers. First token excludes setup. Speed includes all work after token one. The OS file cache is outside the process measurement. Each scan still reads 45.12 GB of packed KV on disk.
- **Controls** · All 32 IDs and logit digests matched at [65K](../runs/dynamic/segments-65536.json) and [130K](../runs/dynamic/segments-130560.json). The [resident reader](#decoding-directly-from-packed-kv) is faster there.

### What changed

- A [30.06 MB table](../experiments/dictionary_attention.py) stores first-layer projections and a row index per input position. During the prompt pass, the reader checks all 1,073,741,824 reconstructed BF16 words against the 2M cache. Only the draft uses the table. Deeper layers still need historical states.
- Three reusable buffers stream 131,072 positions per head at a time. A [Metal kernel](../experiments/segment_metal.py) carries 64 independent FP32 reductions across segments and rounds the final result once. This preserves the tested reduction order.
- We tuned the proposal tree on the code prompt. It now spends up to 16 nodes on two alternatives per step at temperature 0.1. The full verifier still chooses greedily. Both proposal settings and execution changed, so these timings measure their combined effect.

<details>
<summary>Repeat the segmented verification</summary>

Use the same checked cache and references as above. The default controls are the saved independent reports.

```bash
cache=results/checked-4m/cache
out=results/dynamic/segments
python experiments/priority_trial.py "$cache" 2097152 "$out/code.json" --segments --width 16 --fan 2 --temperature 0.1
python experiments/priority_trial.py "$cache" 2097152 "$out/boundary.json" --segments --width 16 --fan 2 --temperature 0.1 --boundary
for n in 65536 130560; do
  python experiments/priority_trial.py "results/kv-rebuild/$n-265130/session" "$n" "$out/$n.json" --segments --width 16 --fan 2 --temperature 0.1
done
CHECK_MODEL=1 PYTHONPATH=experiments python -m unittest test_segment_verify test_priority_verify test_priority_results
```

For intermediate checkpoints, pass the same length to `decode_reference.py --tokens` and `priority_trial.py`. Supply the resulting reference with `--control`.

</details>

## Keeping verification under 5 GB

The [tiled reader](../experiments/segment_verify.py) waits until the first proposal needs each layer to load its weights. It subdivides each disk segment into **16,384-row GPU tiles** and schedules candidate queries together on each stripe. The same FP32 sums continue across tiles. All candidate paths and scores matched the earlier segmented reader on their shared tests.

| Code prompt | Matches | Setup | First token | Verified tokens/s | Peak RAM | Logical reads per token |
|---|---:|---:|---:|---:|---:|---:|
| [65,536](../runs/dynamic/tiled-65536.json) | 32/32 | 1.91 s | 2.03 s | 10.740 | 4.47 GB | 0.18 GB |
| [130,560](../runs/dynamic/tiled-130560.json) | 32/32 | 2.85 s | 2.79 s | 5.473 | 4.48 GB | 0.58 GB |
| [1,048,576](../runs/dynamic/tiled-1048576.json) | 32/32 | 11.49 s | 17.16 s | 0.738 | 4.74 GB | 4.94 GB |
| [2,097,152](../runs/dynamic/tiled-2097152.json) | 32/32 | 21.92 s | 33.64 s | 0.627 | 4.80 GB | 7.05 GB |

- **Independent checks** · IDs and BF16 logit digests matched at all lengths. We also checked BF16 hidden digests against the separate two-head decoder at [1M](../runs/dynamic/reference-1048576.json) and [2M](../runs/dynamic/reference-2097152.json). The 1M control used the sealed prefix of the same archive.
- **Repeatability** · The [2M code pilot](../runs/dynamic/tiled-pilot-2097152.json) reached 0.919 tokens/s. The repeat above used the same five full scans. Verified tokens arrived in four groups after the first token. The longest pause was 13.88 s on the repeat.
- **Four additional prompts** · The [pilot](../runs/dynamic/tiled-pilot-boundary-2097152.json) reached 0.471 tokens/s median. The [repeat](../runs/dynamic/tiled-boundary-2097152.json) reached 0.472 tokens/s median at 4.81 GB peak. Median time to first token was 35.21 s after a shared 20.79 s setup.
- **Interpretation** · These are process peaks on the M5, excluding OS file cache. The 2M archive still requires 45.12 GB of disk KV. The first token follows setup. Speeds cover tokens 2–32, including verification. At 1M and 2M the code prompt first hit a stop token at positions 15 and 7. Continuing the numeric check beyond them measures throughput, not answer quality.

<details>
<summary>Repeat the tiled runs</summary>

Use the preceding commands with `--tiled` in place of `--segments` and a fresh output directory. The 1M code run reuses the same checked archive.

```bash
cache=results/checked-4m/cache
out=results/dynamic/tiled
python experiments/decode_reference.py "$cache" "$out/control-1m.json" --tokens 1048576
python experiments/priority_trial.py "$cache" 1048576 "$out/code-1m.json" --control "$out/control-1m.json" --tiled --width 16 --fan 2 --temperature 0.1
python experiments/priority_trial.py "$cache" 2097152 "$out/code-2m.json" --tiled --width 16 --fan 2 --temperature 0.1
python experiments/priority_trial.py "$cache" 2097152 "$out/four-2m.json" --tiled --width 16 --fan 2 --temperature 0.1 --boundary
PYTHONPATH=experiments python -m unittest test_priority_results
CHECK_MODEL=1 PYTHONPATH=experiments python -m unittest test_segment_verify
```

</details>

## Checking the archive during the prompt

A separate startup check read the entire packed archive before Qwen could begin. The [pipelined reader](../experiments/prompt_archive.py) hashes the compressed pages as it decodes them. It also reads the next KV head while Qwen processes the current one.

| Code prompt | Setup | Prompt | Time to first token including setup | All 32 including setup | Verified tokens/s | Process peak |
|---|---:|---:|---:|---:|---:|---:|
| [1M](../runs/dynamic/pipeline-1048576.json) | 2.08 s | 15.66 s | 17.74 s | 59.50 s | 0.742 | 4.76 GB |
| [2M separate check](../runs/dynamic/tiled-2097152.json) | 21.92 s | 33.64 s | 55.56 s | 104.98 s | 0.627 | 4.80 GB |
| [2M pipelined](../runs/dynamic/pipeline-2097152.json) | 2.05 s | 27.23 s | **29.28 s** | 77.57 s | 0.642 | 4.85 GB |
| [2M repeat](../runs/dynamic/pipeline-repeat-2097152.json) | 2.10 s | 32.53 s | **34.63 s** | 85.53 s | 0.609 | 4.85 GB |

- **One fewer pass** · At 2M each request checked all 1,792 files and 45,124,044,308 packed bytes during prompt processing. A first prediction costs one archive read. The remaining 31 positions still cost four more. These are logical bytes, independent of operating system caching.
- **Before release** · The 2M reader checks the sealed manifest, then every file digest and byte count before the first callback. Later reads assume immutable files and reject changes to file identity, size or timestamps. [Negative controls](../experiments/test_prompt_archive.py) exercise failed digests, missing reads, extra bytes and file replacement.
- **Parity** · The same candidate paths and scores matched at all four sizes, including the [65K](../runs/dynamic/pipeline-65536.json) and [130K](../runs/dynamic/pipeline-130560.json) raw controls. Raw sessions still check files at open. Generation speed excludes the first token. Total times start at session open and exclude creating the archive and launching Python.

To repeat with the same archive, use `--pipeline` in place of `--tiled` above and choose new report paths. Run `PYTHONPATH=experiments python -m unittest test_prompt_archive test_priority_results` on macOS to check the saved data and failure paths.

## Refreshing historical rows while generating

At 2M, the [live reader](../experiments/live_kv.py) adds newly relevant historical KV to the next proposal round. Every prediction still comes from the full verifier.

| 2M code prompt | Verified positions | Full scans | KV per prediction | Peak process | Verified tokens/s |
|---|---:|---:|---:|---:|---:|
| [Smaller sample](../runs/dynamic/pipeline-2097152.json) | 32/32 | 5 | 7.05 GB | 4.85 GB | 0.642 |
| [Larger sample, pilot](../runs/dynamic/large-pilot-2097152.json) | 32/32 | 3 | 4.23 GB | 6.04 GB | 1.057 |
| [Larger sample, repeat](../runs/dynamic/large-2097152.json) | 32/32 | 3 | 4.23 GB | 5.96 GB | 0.924 |
| [Larger sample with refresh](../runs/dynamic/live-2097152.json) | 32/32 | 4 | 5.64 GB | 6.08 GB | 0.751 |

- **What changed** · The larger draft keeps up to 131,072 rows per head in layers 2–8 and 65,536 rows in the later layers. It checks up to 20 candidate nodes per scan. We tuned these choices on the code prompt. The first layer still uses all positions.
- **What moved** · Each live scan uses the last committed token's query to select one row per 4,096 positions in each sampled head. A fresh row gets unit weight. An overlapping base sample is masked to avoid double counting. Earlier additions expire on the next refresh.
- **What helped** · Larger samples and wider trees reduced reads. Live refresh changed the second tree after each first round released the same 15 predictions. Two updates supplied 22,518 and 22,566 selections outside the prompt sample. They cost an additional verification pass on this question. Counts include repeats across heads, layers and rounds.
- **What matched** · The code test and [four additional prompts](../runs/dynamic/live-boundary-2097152.json) matched **160/160** greedy IDs and every corresponding BF16 hidden and logit digest. The four additional prompts reached 0.427 tokens/s median at 6.14 GB peak, with a 29.73 s median first token after setup. All five still hit stop tokens early. We continued to 32 positions to test numerical parity.
- **Smaller controls** · All 32 predictions and logit digests matched at [65K](../runs/dynamic/live-65536.json) and [130K](../runs/dynamic/live-130560.json). At 65K the draft already holds every row. The 130K run refreshed 20 sampled layers.
- **1M check** · The [live reader](../runs/dynamic/live-1048576.json) matched 32/32 positions at **1.072 tokens/s** and **6.02 GB** peak. The first token took 15.20 s after 2.06 s of setup. Four scans averaged 2.82 GB per prediction. The first stop token was at position 15.
- **Width check** · At 2M, [24 candidate nodes](../runs/dynamic/live-24-2097152.json) still required four scans and slowed to 0.568 tokens/s. Both widths selected the same initial set of historical rows from the committed query. Each trial measures one prompt.

<details>
<summary>Compare fixed and live proposals on the same 2M cache</summary>

```bash
cache=results/checked-4m/cache
out=results/dynamic/live
python experiments/priority_trial.py "$cache" 2097152 "$out/fixed.json" --large --width 20 --fan 2 --temperature 0.1
python experiments/priority_trial.py "$cache" 2097152 "$out/live.json" --refresh-band 4096 --width 20 --fan 2 --temperature 0.1
python experiments/priority_trial.py "$cache" 2097152 "$out/four.json" --refresh-band 4096 --width 20 --fan 2 --temperature 0.1 --boundary
PYTHONPATH=experiments python -m unittest test_live_kv test_priority_results
```

For the 1M check use 1,048,576 positions with the same live settings. For the wider 2M trial use `--width 24`. Give each run its own output filename.

The [tests](../experiments/test_live_kv.py) check that rejected children cannot choose rows, overlapping positions keep unit mass and refresh buffers stay bounded. They also compare the one-exponential softmax update against the original attention kernel at widths 1, 17, 20 and 32.

</details>
