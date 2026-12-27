# Live KV retrieval at 2M

Qwen checks each proposed continuation against the full history. As it checks, it [selects rows](dynamic_kv.md#refreshing-historical-rows-while-generating) for the next draft using the latest committed token. Can we fit those updates under 5 GB?

## First prediction and continued generation

All trials below use the [same verified prefix](full_reference.md) and [32-position code check](../runs/dynamic/reference-2097152.json). The first prediction includes opening the archive, setting up Qwen and processing the prompt.

| Draft selector | First prediction | Peak RAM | Full passes | KV read per prediction | Tokens/s after first |
|---|---:|---:|---:|---:|---:|
| [Original, 20 nodes](../runs/dynamic/live-2097152.json) | 26.72 s | 6.08 GB | 4 | 5.64 GB | 0.751 |
| [Batched, 20 nodes](../runs/dynamic/rank-wide-2097152.json) | 23.70 s | 6.08 GB | 4 | 5.64 GB | 0.682 |
| [Batched, smaller sample, 16 nodes](../runs/dynamic/rank-2097152.json) | 18.26 s | 4.86 GB | 6 | 8.46 GB | 0.450 |

- **Startup** · [Two Metal kernels](../experiments/priority_rank.py) rank historical rows for the draft in batches of 48 queries. They compute each query's normalizer, then sum its probabilities directly into the row scores. This avoids allocating an entire FP32 probability matrix.
- **Tradeoff** · The smaller sample kept 65,536 rows per head in layers 1–7 and 32,768 in layers 8–27. Layer 0 uses a checked table of token projections. Smaller samples and narrower trees saved RAM. On this prompt they required two extra scans.
- **Verification** · The selector is approximate. Reordering FP32 additions can even change which rows enter the draft. The full verifier still checked all positions in the 45.12 GB packed prefix. The smaller sample used 95,695 additional live selections, counting repeats across rounds, layers and heads.
- **Timing** · Each entry is a separate run on an M5 MacBook Air. Speed includes proposals, rejected branches and reading the cache. Disk reads are logical bytes. Process peak excludes the OS file cache. The timings vary with system load.

## What matched?

- **2M** · The smaller sample matched **160/160 greedy IDs** and every BF16 hidden-state and logit digest. The [four additional prompts](../runs/dynamic/rank-boundary-2097152.json) took 4–8 full passes each. Peak process memory reached **4.88 GB** and generation speed ranged from 0.272 to 0.635 tokens/s, with a median of **0.399**.
- **Short controls** · All 32 IDs and logit digests matched the stock decoder at both [65,536](../runs/dynamic/rank-65536.json) and [130,560](../runs/dynamic/rank-130560.json) positions.
- **What a user would see** · The first stop tokens appeared at positions 7, 9, 1, 14 and 2. The third prompt would give an empty answer. We kept decoding to check the arithmetic. Qwen2.5-1.5B is configured for 131,072 positions. Matching the extrapolated decoder leaves both answer quality and interactive speed open.

## Reproduce

Use the [checked 2M cache](full_reference.md#run-a-checked-build-with-one-command). If building from scratch, stop at 2,097,152. Run each command separately in the project environment with a fresh output directory.

```bash
cache=results/checked-4m/cache
out=results/dynamic/rank
python experiments/priority_trial.py "$cache" 2097152 "$out/code.json" --fused-rank 32768 --refresh-band 4096 --width 16 --fan 2 --temperature 0.1
python experiments/priority_trial.py "$cache" 2097152 "$out/four.json" --fused-rank 32768 --refresh-band 4096 --width 16 --fan 2 --temperature 0.1 --boundary
python experiments/priority_trial.py "$cache" 2097152 "$out/wide.json" --fused-rank 65536 --refresh-band 4096 --width 20 --fan 2 --temperature 0.1
PYTHONPATH=experiments python -m unittest test_priority_results
```

The [saved-report audit](../experiments/test_priority_results.py) works without MLX. On the tested Metal backend, run `PYTHONPATH=experiments python -m unittest test_priority_rank test_live_kv` to compare the kernels with the baseline and check that only the committed query selects live rows.

## Verifying layer zero from the token table

The first layer is unusual. Before rotary position encoding, two occurrences of the same token have identical keys and values. That lets us replace **one layer's disk reads** with a table of 21,161 distinct projections, an index for each input position and the rotary scale.

| First layer at 2,097,152 positions | Size |
|---|---:|
| Unpacked BF16 keys and values | 2.15 GB |
| Packed keys and values in the original archive | 1.62 GB |
| Checked projection table and position indices | **30.06 MB** |

1. **Check once per prompt.** Reconstruct both heads at every absolute position. Compare all **1,073,741,824 BF16 words** with the archived layer before emitting a prediction.
2. **Reuse exact work.** Within a round, reuse the draft’s first-layer attention only when every query and causal suffix byte matches. For any other node, evaluate the full history from the [checked table](../experiments/dictionary_attention.py).
3. **Read the other 27 layers.** Their keys depend on prior context. Each verification round still reads 43.51 GB of packed KV. The full 45.12 GB archive stays on disk. A smaller read volume does not guarantee a lower time per token.

[The 2M code run](../runs/dynamic/table-2097152.json) reused 58 of 67 first-layer attention outputs across five verification rounds. This saved **8.09 GB of logical reads**, from 270.74 GB to 262.65 GB for 32 predictions. The two runs produced identical trees, live selections, token IDs, hidden states and logits. Throughput barely changed at **0.449 vs 0.450 tokens/s**. Process peak was **4.84 GB**.

[65K](../runs/dynamic/table-65536.json) and [130K](../runs/dynamic/table-130560.json) controls also matched their earlier trees and predictions. To repeat the comparison add `--verify-table` to the smaller-sample command above and choose a fresh output filename.

The [tests](../experiments/test_segment_verify.py) change the query, suffix keys, values and length independently, invalidate a checked head and exercise a tree with no draft. Cached work expires after one verification round.

## A longer check on four prompts

One prompt extends the old code control. Three new prompts ask for a function, a filename and a number sequence. Each uses the same checked 2M prefix and a fresh suffix.

| Prompt | Matched | First token | Verified tokens/s | Longest pause | Decode rounds | First stop |
|---|---:|---:|---:|---:|---:|---:|
| Code anchor | 64/64 | 19.55 s | 0.422 | 17.71 s | 9 | 7 |
| Clamp function | 64/64 | 16.63 s | 0.345 | 17.13 s | 11 | 3 |
| Copy a filename | 64/64 | 17.15 s | 0.378 | 17.42 s | 10 | 9 |
| Continue a sequence | 64/64 | 16.65 s | 0.338 | 18.16 s | 11 | 7 |

- **6.14 GB peak** · Setup took 2.37 s once. The first-token times start after setup. The three new prompts reached a median of **0.345 verified tokens/s** after that first prediction.
- **7.67 GB per prediction** · Logical disk reads include prompt processing. Each of the 41 decode rounds checked all positions, with layer zero computed from the table.
- **Independent checks** · The [stock decoder](../experiments/continuation_reference.py) read both KV heads and evaluated each prompt separately. Its results for the first 32 code positions matched the earlier independent control. It shared disk reads across prompts, so its timing is excluded from the single-request speed table.
- **Blind comparison** · The verifier ran each prompt from scratch. It opened the [reference scores](../runs/dynamic/extended-2097152.json) after completing all four continuations. Compare the [trees, live selections, timings and released scores](../runs/dynamic/table-extended-2097152.json).
- **User experience** · A normal application would stop at the first end-of-text token. These 64-position tests continue through that token to catch numerical differences. None of the three new completions answered the prompt. The filename prompt requested `willow-472.tar`. Both decoders produced `5 to (i`, a blank line and `The.` before stopping.

Run the control and the verifier separately. Use a fresh output directory.

```bash
cache=results/checked-4m/cache
out=results/dynamic/long
python experiments/continuation_reference.py "$cache" "$out/stock.json" --extended
python experiments/priority_trial.py "$cache" 2097152 "$out/table.json" --extended --control "$out/stock.json" \
  --verify-table --fused-rank 65536 --refresh-band 16384 --width 16 --fan 2 --temperature 0.1
```

## How much time does verification take?

The full verifier keeps the 64 attention sums for each query in FP32 between GPU calls. Increasing the number of positions per call reduces dispatches without changing the order of additions. A 131,072-row disk segment needs eight calls at 16K and two at 64K.

**Diagnostic with known inputs.** We supplied the correct continuation from the [independent code run](../runs/dynamic/reference-2097152.json) to remove guessing and rejection costs. Each trial read all 28 layers (45.12 GB) once. The table gives the mean of two runs per setting in [alternating order](../runs/dynamic/verification-cost-2097152.json).

| Known positions in one scan | 16,384 rows per call | 65,536 rows per call |
|---:|---:|---:|
| 12 | 8.07 s | 7.98 s |
| 16 | 9.15 s | 7.75 s |
| 31 | 18.48 s | 16.28 s |

All 12 scans matched every expected ID and BF16 hidden and logit digest. The process peaked at **4.58 GB**. The 16-position check took almost eight seconds even with every input provided. Improving guesses alone would leave this cost in the current implementation.

**Generation with the larger tiles.** We repeated the [same four requests](../runs/dynamic/tile-extended-2097152.json) without access to the control answers during generation.

| Same four requests | 16K tiles | 64K tiles |
|---|---:|---:|
| Tokens/s after first prediction¹ | 0.345 | **0.434** |
| First prediction after setup¹ | 16.65 s | 16.79 s |
| Verification per round² | 15.15 s | 11.71 s |
| Longest gap between releases | 18.16 s | 14.31 s |
| Time for all four requests, excluding setup | 755.07 s | 605.97 s |
| Process peak | 6.14 GB | 6.10 GB |

¹ Median across the three newer prompts. ² Median across all 41 verification rounds. Each setting ran once. System load affects timings.

Every branch, live selection and released score matched across both runs. Both read **7.67 GB per prediction** including the prompts. Faster checks left the early stops and poor answers unchanged.

To reproduce, reuse the cache and control above. The cost diagnostic uses the repository's frozen 32-position reference. The generation run opens its 64-position control after finishing all four requests.

```bash
python experiments/verification_cost.py "$cache" "$out/verification-cost.json"
python experiments/priority_trial.py "$cache" 2097152 "$out/tile.json" --extended --control "$out/stock.json" \
  --verify-table --fused-rank 65536 --refresh-band 16384 --width 16 --fan 2 --temperature 0.1 --tile-rows 65536
PYTHONPATH=experiments python -m unittest test_priority_results
```

## When would a real request finish?

The [early-stop trial](../runs/dynamic/eos-2097152.json) ended each 2M request at Qwen's first **verified** end-of-text token. If a proposal predicts a stop, we check the partial tree immediately. Only the full decoder can end the request.

| Same request | Text tokens before stop | Total time after setup | Verification rounds |
|---|---:|---:|---:|
| Sort items | 6 | 27.12 s | 1 |
| Clamp a value | 2 | 24.60 s | 1 |
| Copy a filename | 8 | 26.67 s | 1 |
| Continue a sequence | 6 | 36.76 s | 2 |

- **22 output tokens and 4 stops** matched the independent decoder, including hidden and logit digests. None of the four responses solved its task. For example, the clamp answer was `to.`.
- **1.98 s setup** · Median time after setup was 16.28 s to the first prediction and 26.90 s until completion. Process peak was 6.10 GB.
- **Disk reads** · Each request read 45.12 GB for the prompt and 43.51 GB per verification round. Only the sequence request needed a second round, so only that request used live rows selected during generation for a subsequent draft.

To reproduce, add `--until-eos` to the four-prompt generation command above and use a fresh report path. The [negative control](../experiments/test_priority_verify.py) makes every draft predict a false stop and verifies that the decoder still releases the original sequence.

## Can one scan finish a request?

**Two of four requests finished in the prompt scan.** The [joint reader](../experiments/joint_prompt.py) uses the last 24 archived IDs as a temporary prompt to sample historical KV once. It discards that temporary suffix. For each new request it drafts a tree, checks the actual prompt and every candidate together, and releases only the path chosen by full attention. A wrong guess triggers a correction and, if needed, another scan.

| Reader at 2M | Peak RAM | Cold first release | Median completion after setup | Four requests incl. setup | Logical KV reads in total |
|---|---:|---:|---:|---:|---:|
| [Separate passes](../runs/dynamic/eos-2097152.json) | 6.10 GB | 18.82 s | 26.90 s | 117.14 s | 398.02 GB |
| [Joint, same sample size](../runs/dynamic/joint-2097152.json) | 6.07 GB | 31.87 s | 19.29 s | 92.54 s | 312.63 GB |
| [Joint, half the rows](../runs/dynamic/joint-small-2097152.json) | 4.84 GB | 30.59 s | 20.70 s | 105.74 s | 312.63 GB |

- **Cost of reuse** · Joint setup includes an extra 45.12 GB pass. That delays the first request. Both joint runs used seven scans in total, down from nine. Each fallback reads 43.51 GB. Timings are single runs on the same four prompts. Totals sum setup, sequential generation and cleanup.
- **Exactness** · All 26 predictions, including four stops, matched the [independent reference](../runs/dynamic/extended-2097152.json) in token ID, hidden-state digest and logit digest. The answers were still wrong. A first release can include several predictions. No sustained rate is reported for a single release.
- **Controls** · [65K](../runs/dynamic/joint-small-65536.json) and [130K](../runs/dynamic/joint-small-130560.json) each matched stock Qwen for 32 tokens and logit digests. [Model tests](../experiments/test_joint_prompt.py) force a wrong first guess, a correct sibling, a partially correct path and cancellation.

Use the checked 2M prefix and a fresh filename per run. The command opens the reference scores only after generation. Use `--fused-rank 65536` to repeat the larger sample.

```bash
python experiments/priority_trial.py "$cache" 2097152 "$out/joint-small.json" \
  --extended --until-eos --joint --width 16 --fan 2 --temperature 0.1 --fused-rank 32768
PYTHONPATH=experiments python3 -m unittest test_joint_results
```

## Eight new requests at 2M

All three configurations matched **100/100** predictions on eight new prompts, including 98 text tokens and two stop tokens. We ran one calibration check first, then the eight requests individually. Each ended at the first stop or 16 predictions. We kept the sample size, branch settings and GPU tiles fixed across runs.

| Eight new prompts | [Separate passes](../runs/dynamic/requests-separate-2097152.json) | [Joint scan](../runs/dynamic/requests-joint-2097152.json) | [Joint, overlapped](../runs/dynamic/requests-overlap-2097152.json) |
|---|---:|---:|---:|
| Peak process RAM, including setup | 4.90 GB | 4.85 GB | 4.85 GB |
| Median first release | 16.92 s | 18.36 s | 17.18 s |
| Median time to stop or limit | 38.68 s | 28.52 s | 27.26 s |
| Scans | 23 | 15 | 15 |
| Logical KV reads | 1,013.57 GB | 665.53 GB | 665.53 GB |
| Text tokens/s including prompt processing and cleanup | 0.329 | 0.445 | 0.473 |

- **Cold cost** · Including setup and the original code prompt, all nine requests took 328.87 s, 263.38 s and 242.50 s, respectively. The table excludes that first prompt and setup from timings and reads. Each configuration ran once.
- **Overlap** · A separate [MLX stream](../experiments/prefetch_head.py) runs prompt attention while the other stream selects KV rows or checks candidates. We wait for both before reusing a buffer. The two joint runs produced identical trees, historical selections and scores. Cold first release took 27.16 s with overlap, versus 21.03 s for separate passes.
- **What matched** · The [stock two-head control](../runs/dynamic/requests-stock-2097152.json) measured each active suffix separately and shared disk reads. All three runs matched every greedy ID, hidden-state digest and logit digest. Six new requests reached the length limit. The file-path request stopped immediately. Both decoders missed `12 × 9`.
- **What this tests** · Numerical fidelity beyond Qwen's configured context. These requests give no evidence of reliable factual recall. The full cache still occupies 45.12 GB on disk.

Use the same checked prefix as above. The control uses stock decoder blocks and the original 2M archive. It never shares private suffixes.

```bash
python experiments/continuation_reference.py "$cache" "$out/requests-stock.json" --requests
for mode in separate joint overlap; do
  flags=()
  if [ "$mode" != separate ]; then flags+=("--$mode"); fi
  python experiments/priority_trial.py "$cache" 2097152 "$out/requests-$mode.json" \
    --requests --control "$out/requests-stock.json" --verify-table --tile-rows 65536 \
    --refresh-band 16384 --fused-rank 32768 --width 16 --fan 2 --temperature 0.1 "${flags[@]}"
done
```

## Reopening a saved sample at 2M

The optional `--pilot-file` saves the rows used for drafting. It costs **1.16 GB extra on disk** and avoids one 45.12 GB setup read on each restart. The first live request still checks every original KV file before releasing a prediction.

| Single run, same nine requests | [Fresh sample](../runs/dynamic/requests-overlap-2097152.json) | [Reopened sample](../runs/dynamic/requests-reopen-2097152.json) |
|---|---:|---:|
| Setup | 14.91 s | 3.50 s |
| First release including setup | 27.16 s | 24.06 s |
| Total including setup and cleanup | 242.50 s | 247.42 s |
| Logical KV and sample reads | 799.28 GB | 755.32 GB |
| Peak RAM | 4.85 GB | 4.84 GB |

- **Identical** · All 107 predictions, hidden and logit digests, draft trees and live row selections matched, including the calibration request.
- **Tradeoff** · Setup got faster. The full run took 4.92 s longer. Reopening moves checksum work into the first request and leaves generation scans unchanged.
- **Privacy** · The file contains historical KV rows and sample weights. Keep it private. It can be deleted and rebuilt from the archive.

Use a new sample path. The [first command](../runs/dynamic/pilot-save-2097152.json) also checks 32 positions on the code control. The second command reopens the file in a new process.

```bash
flags=(--overlap --pilot-file "$out/pilot.safetensors" --fused-rank 32768 --width 16 --fan 2 --temperature 0.1)
python experiments/priority_trial.py "$cache" 2097152 "$out/pilot-save.json" "${flags[@]}"
python experiments/priority_trial.py "$cache" 2097152 "$out/requests-reopen.json" "${flags[@]}" --requests
PYTHONPATH=experiments python3 -m unittest test_joint_results
```

## Eight different prompts with a 32-token limit

Does the shorter test predict performance on new inputs? The same reader needed **20 scans** for eight different prompts, up from 15 on the earlier set. Every new answer hit a verified end token before the limit.

| 2,097,152 tokens, one request at a time | [16-token limit](../runs/dynamic/requests-overlap-2097152.json) | [32-token limit](../runs/dynamic/requests32-overlap-2097152.json) |
|---|---:|---:|
| Greedy IDs and hidden / logit digests matched | 100/100 | 110/110 |
| Text tokens + end tokens | 98 + 2 | 102 + 8 |
| Median first release | 17.18 s | 16.01 s |
| Median completion | 27.26 s | 31.10 s |
| Logical KV reads | 665.53 GB | 883.06 GB |
| Peak process memory | 4.85 GB | 4.86 GB |
| Text tokens/s | 0.473 | 0.393 |

- **Timing** · Each column uses different questions, so the difference cannot be attributed to length alone. Rates include prompt processing, rejected branches and cleanup. The second run took 259.50 s plus setup and a warmup question (297.16 s overall).
- **Fidelity** · All 16,712,960 logits and 405,504 hidden values on the eight new requests matched the [stock two-head control](../runs/dynamic/requests32-stock-2097152.json) by BF16 digest. The control and reader used the same checked 45.12 GB history. Only the control shared disk reads across requests.
- **Answer quality** · Both missed the 45-minute train trip and produced just `l` for a label-copying task. Matching the reference also reproduces its errors beyond Qwen's configured 131,072 positions.

Use the same cache and a fresh output directory. The reader opens the control after finishing the last request.

```bash
python experiments/continuation_reference.py "$cache" "$out/stock32.json" --requests32
python experiments/priority_trial.py "$cache" 2097152 "$out/overlap32.json" --requests32 \
  --control "$out/stock32.json" --overlap --width 16 --fan 2 --temperature 0.1 --fused-rank 32768
PYTHONPATH=experiments python3 -m unittest test_joint_results
```

## Sampling across the prefix at 2M

The default pilot uses the last 24 input tokens and ranks historical KV with the final eight query vectors per head. The optional `--spread-pilot` takes 24 evenly spaced token IDs from the archive and uses all 24 positions for ranking. Both choose draft rows before seeing a question. Each release still requires a full-attention check.

| Eight requests per set | Scans | KV reads | Median completion | Text tokens/s | Peak RAM |
|---|---:|---:|---:|---:|---:|
| [16 max · last](../runs/dynamic/requests-overlap-2097152.json) | 15 | 665.53 GB | 27.26 s | 0.473 | 4.85 GB |
| [16 max · spread](../runs/dynamic/requests-spread-2097152.json) | 13 | 578.52 GB | 21.33 s | 0.538 | 4.85 GB |
| [32 max · last](../runs/dynamic/requests32-overlap-2097152.json) | 20 | 883.06 GB | 31.10 s | 0.393 | 4.86 GB |
| [32 max · spread](../runs/dynamic/requests32-spread-2097152.json) | 18 | 796.05 GB | 28.50 s | 0.409 | 4.85 GB |

- **Saved reads** · The spread pilot saved 174.02 GB over 16 questions. All 210 greedy IDs, hidden and logit digests matched the same references, including ten end tokens. The table excludes setup and the warmup question. Rates include prompt time, rejected drafts and cleanup.
- **Startup** · Sampling more queries cost extra setup time. Including setup, the first release took 35.82 s and 39.26 s. The two full runs took 218.03 s and 288.55 s. Each setting ran once. Speed depends on the questions and system load.
- **Checks** · All 32 token IDs and logit digests matched the stock decoder at [65,536](../runs/dynamic/spread-65536.json) and [130,560](../runs/dynamic/spread-130560.json) positions. Saved pilots are specific to the archive and sampling method.

Use the checked cache and the saved controls. Choose a fresh output directory.

```bash
for suite in requests requests32; do
  python experiments/priority_trial.py "$cache" 2097152 "$out/$suite-spread.json" \
    "--$suite" --spread-pilot --width 16 --fan 2 --temperature 0.1 --fused-rank 32768
done
PYTHONPATH=experiments python3 -m unittest test_joint_results
```
