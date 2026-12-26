# Full attention with the KV cache on disk

**At 2,097,152 input tokens, Qwen used 2.48 GB of peak process RAM for inference.** The reader loaded weights one layer at a time and read the two KV heads separately. It matched all 12 tested predictions without running the model over the original input again.

[Results](#dense-extensions-beyond-the-1m-anchor) · [Reproduce](#run-a-checked-build-with-one-command) · [4M status](status-attention.md) · [Failure cases](attention_checks.md)

## Dense extensions beyond the 1M anchor

The split-head reader and a separate two-head reference agreed at **four checkpoints**. Each check reused the verified prefix and independently computed the next **262,144 positions**. Both used the same Qwen weights and MLX kernels.

| Reference boundary | K/V digests | New final rows | Greedy IDs | Prompt hidden values | Logits | Reference peak |
|---|---:|---:|---:|---:|---:|---:|
| [After 1,310,720](../runs/research/attention-1310720.json) | [56/56](../runs/research/audit-1310720.json) | [262,144/262,144](../runs/research/hidden-1310720.json) | 12/12 | 66,048 | 1,823,232 | [2.36 GB](../runs/research/audit-1310720.time) |
| [After 1,572,864](../runs/research/attention-1572864.json) | [56/56](../runs/research/audit-1572864.json) | [262,144/262,144](../runs/research/hidden-1572864.json) | 12/12 | 66,048 | 1,823,232 | [2.77 GB](../runs/research/audit-1572864.time) |
| [After 1,835,008](../runs/research/attention-1835008.json) | [56/56](../runs/research/audit-1835008.json) | [262,144/262,144](../runs/research/hidden-1835008.json) | 12/12 | 66,048 | 1,823,232 | [3.17 GB](../runs/research/audit-1835008.time) |
| [After 2,097,152](../runs/research/attention-2097152.json) | [56/56](../runs/research/audit-2097152.json) | [262,144/262,144](../runs/research/hidden-2097152.json) | 12/12 | 66,048 | 1,823,232 | [3.60 GB](../runs/research/audit-2097152.time) |

- **What matched** · The K and V tensors in all 28 layers and every new final hidden row matched by SHA-256. For three prompts after each prefix we checked four greedy IDs per prompt and the BF16 hidden and logit digests.
- **Answer quality** · At 2M, one prompt [ended immediately](#what-did-qwen-generate-after-2097152-tokens). The comparisons measure agreement with the reference. We did not score factual recall.
- **No history replay** · [All 12 predictions matched again](attention_checks.md#queries-without-the-token-archive) with the token archive removed from the reader’s directory.

<details>
<summary>Inside the last extension · 7,340,032 hidden rows</summary>

The [fourth check](../runs/research/chain-2097152.json) started at position 1,835,008 and took [23,795.92 s](../runs/research/audit-2097152.time). We also checked the intermediate hidden states for these last 262,144 positions. Each position counts once per layer.

| 2M extension | Rows compared | BF16 values checked by digest |
|---|---:|---:|
| [Layers 1–27](../runs/research/layers-2097152.json) | 7,077,888 | 10,871,635,968 |
| [Layer 28](../runs/research/hidden-2097152.json) | 262,144 | 402,653,184 |
| **All 28 layers** | **7,340,032** | **11,274,289,152** |

</details>

### Measured reader costs

At 2M, keeping BF16 weights and KV in RAM would take **63.22 GB** before runtime overhead. The reader peaked at **2.48 GB** including runtime, excluding the OS file cache. Each prediction scans **45.12 GB** of packed KV. The filesystem cache can serve some of these reads.

| Prefix | Extension peak | Packed K/V | Peak reader | First prediction | Four predictions | Tokens 2–4 | Reader process |
|---:|---:|---:|---:|---:|---:|---:|---:|
| [1,310,720](../runs/research/seg-1310720.json) | 1.69 GB | 28.20 GB | [2.25 GB](../runs/research/probe-1310720-after.time) | [11.31 s](../runs/research/probe-1310720-after.json) | 29.25 s | 0.167 tok/s | 121.40 s |
| [1,572,864](../runs/research/seg-1572864.json) | 1.90 GB | 33.84 GB | [2.35 GB](../runs/research/probe-1572864-after.time) | [20.18 s](../runs/research/probe-1572864-after.json) | 53.22 s | 0.097 tok/s | 203.65 s |
| [1,835,008](../runs/research/seg-1835008.json) | 2.17 GB | 39.48 GB | [2.55 GB](../runs/research/probe-1835008-after.time) | [15.83 s](../runs/research/probe-1835008-after.json) | 41.51 s | 0.117 tok/s | 171.77 s |
| [2,097,152](../runs/research/seg-2097152.json) | 2.31 GB | 45.12 GB | [2.48 GB](../runs/research/probe-2097152-after.time) | [27.65 s](../runs/research/probe-2097152-after.json) | 69.43 s | 0.072 tok/s | 275.86 s |

- **Timing** · First and fourth prediction times are medians over three prompts after setup. Tokens 2–4 show the median of three short generation rates. We did not time longer answers.
- **Build** · Each extension covers 262,144 new positions. The 2M extension paused under memory pressure after [5,083.02 s](../runs/research/seg-2097152.1798281570.time) and resumed for [14,316.23 s](../runs/research/seg-2097152.time), totalling 19,399.25 s excluding the pause.

<details>
<summary>RAM calculation, setup and read volume at each checkpoint</summary>

The estimate adds [3,087,428,608 bytes of weights](../experiments/tests/test_results.py) to 28,672 bytes per token (28 layers × 2 heads × 128 values × 2 tensors × 2 bytes). The reader checksums the files and replays the last 512 positions once during setup.

| Query start | Resident estimate | Packed bytes per prediction | Decoded bytes per prediction | Open | 512-row control | All three prompts |
|---|---:|---:|---:|---:|---:|---:|
| [After 1,310,720 tokens](../runs/research/probe-1310720-after.json) | 40.67 GB | 28,202,447,660 | 37,580,963,840 | 13.51 s | 19.72 s | 87.32 s |
| [After 1,572,864 tokens](../runs/research/probe-1572864-after.json) | 48.18 GB | 33,842,795,908 | 45,097,156,608 | 16.42 s | 33.13 s | 152.98 s |
| [After 1,835,008 tokens](../runs/research/probe-1835008-after.json) | 55.70 GB | 39,483,329,308 | 52,613,349,376 | 18.19 s | 28.59 s | 124.10 s |
| [After 2,097,152 tokens](../runs/research/probe-2097152-after.json) | 63.22 GB | 45,124,044,308 | 60,129,542,144 | 22.54 s | 45.85 s | 206.17 s |

The [external clock](../runs/research/seg-1310720.time) at 1,310,720 reported 357.45 s and the builder reported 19,116.68 s. A [monitoring gap](../runs/research/seg-1310720-monitor.json) leaves the discrepancy unresolved. We omit a cumulative build time and report the higher observed peak.

</details>

### What happens when the reader reopens a session?

At 2M the first prediction took **93.20 s including both checks**. The next two prompts in the same process skipped those checks.

| Stage | Time | Logical packed K/V reads |
|---|---:|---:|
| [Open and checksum every file](../experiments/packed_archive.py) | 22.54 s | 45.12 GB |
| [Check the last 512 positions](../experiments/packed_probe.py) | 45.85 s | 45.12 GB |
| [First step of prompt 1](../runs/research/probe-2097152-after.json) | 24.81 s | 45.12 GB |
| **Through the first prediction** | **93.20 s** | **135.37 GB** |
| **Through all 12 predictions** | **274.56 s** | **631.74 GB** |

Stage times sum to 274.56 s. The [whole process](../runs/research/probe-2097152-after.time) took 275.86 s including overhead. Totals use unrounded logical reads and exclude model files. Physical SSD traffic may differ.

<details>
<summary>Disk integrity checks</summary>

The [CPU check](../experiments/history_readback.py) decoded the files in chunks and compared cumulative K/V digests at every segment boundary. The 2M check covers all 16 segments, including the 1,835,008 boundary.

| Prefix | Segments | Packed | Decoded | K/V digests | Wall time | Process peak |
|---|---:|---:|---:|---:|---:|---:|
| [Disk check at 1,310,720](../runs/research/readback-1310720.json) | 10 | 28.20 GB | 37.58 GB | 560/560 | [94.68 s](../runs/research/readback-1310720.time) | 0.33 GB |
| [Disk check at 1,572,864](../runs/research/readback-1572864.json) | 12 | 33.84 GB | 45.10 GB | 672/672 | [426.86 s](../runs/research/readback-1572864.time) | 0.34 GB |
| [Disk check at 2,097,152](../runs/research/readback-2097152.json) | 16 | 45.12 GB | 60.13 GB | 896/896 | [119.48 s](../runs/research/readback-2097152.time) | 0.34 GB |

</details>

### What did Qwen generate after 2,097,152 tokens?

```text
Summarize the last function   ["5", "\n\n", "with", " the"]
Name the imported module      ["<|endoftext|>", "with", "\n\n", "The"]
Continue the program          [" the", " ", "1", "0"]
```

The [reader](../runs/research/probe-2097152-after.json) and [full-width reference](../runs/research/audit-2097152.json) agreed on every step. Neither gave a summary or module name. An application stopping at end-of-text would show an empty response to the second prompt.

<details>
<summary>Earlier prompts and outputs</summary>

### What did Qwen generate after 1,310,720 tokens?

We gave the [same three prompts](../experiments/dense_reference.py) to both implementations. Each quoted string below is one [predicted token](../runs/research/probe-1310720-after.json). Both implementations produced the same four tokens per prompt.

```text
Summarize the last function   [" the", "\n\n", "f", "\n\n"]
Name the imported module      ["<|endoftext|>", "\n\n", "``", "\n\n"]
Continue the program          ["\n\n", "``", "\n\n", "``"]
```

Six tokens were blank lines (`\n\n`). The second prompt immediately predicted the end of text. The benchmark deliberately continued for three more steps to compare numerical results. These short samples gave no useful answers. See [prediction quality at shorter lengths](attention_checks.md#does-the-longer-history-help) for a separate test against actual Python tokens.

### What did Qwen generate after 1,572,864 tokens?

```text
Summarize the last function   ["<|endoftext|>", "y", "(", "k"]
Name the imported module      ["<|endoftext|>", "y", "(", "s"]
Continue the program          [" a", "\n", "       ", "t"]
```

Two prompts ended immediately. We forced the remaining steps for numerical comparison. The third prompt produced a fragment. All 12 predictions matched the reference, including these unhelpful outputs.

### What did Qwen generate after 1,835,008 tokens?

```text
Summarize the last function   ["<|endoftext|>", "<|endoftext|>", ",", ":"]
Name the imported module      ["<|endoftext|>", "<|endoftext|>", "<|endoftext|>", "m"]
Continue the program          ["ort", ",", "<|endoftext|>", "',"]
```

The [reader](../runs/research/probe-1835008-after.json) and [reference](../runs/research/audit-1835008.json) predicted end-of-text six times in 12 steps. Two prompts ended on the first step. The third reached end-of-text on step three.

</details>

### Two independent builds at 1,048,576 tokens

1. **Check the base model.** At 131,072 positions, compare against [stock MLX-LM](benchmarks.md#stock-qwen-vs-kv-rebuild). Longer inputs extrapolate Qwen’s original rotary positions, with no scaling or sliding window.
2. **Build the anchor twice.** The [two-head build](../runs/overnight/million-build.json) and [split-head build](../runs/research/seg-1048576.json) agreed on all 56 K/V digests. The original million-token run sampled the hidden states at eight block ends.
3. **Check predictions.** At 524,288, 786,432 and 1,048,576 tokens, the [independent decoder](../runs/research/prefix-audit-1048576.json) matched 36/36 token IDs, 198,144 hidden values and 5,469,696 logits.
4. **Extend the checked prefix.** At each step, the [reference](../experiments/streamed_reference.py) verified and reused the previous KV, then computed the new positions with both heads together. The [chain report](../runs/research/chain-2097152.json) identifies the reused prefix.

## Check the published results

Use Python 3.11+ from the repository root. This checks the saved records without running inference.

```bash
python3 experiments/attention_evidence.py --directory runs/research --through 2097152
```

Expect `reader_passed` to be true and `full_4m_reader_passed` to be false.

## Run a checked build with one command

Complete the [Apple Silicon setup](method.md#reproduce). The disk codec also needs a C11 compiler such as Apple Clang. Use a fresh private output directory for each independent build.

**Start small** with a 3,072-token run. The [published check](../runs/research/dense-run-small.json) matched 12 predictions at each of two boundaries.

```bash
python experiments/dense_run.py --directory results/checked-small \
  --native runs/research/stock-1024.json --tokens 3072
```

**Repeat the 2M result.** This prepares the 4M input but stops computation and verification at 2,097,152. Budget 45.12 GB for KV at this stop, plus scratch space, model files and the 24 GB free-space reserve.

```bash
python experiments/dense_run.py --directory results/checked-4m \
  --native runs/overnight/native-reference.json --tokens 4194304 \
  --anchored --through 2097152 --reserve-gb 24
```

For the optional [intermediate hidden checks](#how-to-check-intermediate-hidden-rows), start the checkpoint monitor in a second terminal before the final reference pass. Review `results/checked-4m/summary.json` and run the evidence check above with `--directory results/checked-4m`. The [runner](../experiments/dense_run.py) rebuilds the split-head cache and checks the published stock and million-token references.

### Pause and resume

- To stop early, press **Ctrl+C once** and let the process exit. Keep the entire output directory. Repeat the same command to resume. An unfinished layer or reader may run again.
- To reproduce the milestones separately, set `--through` to `1310720`, `1572864`, `1835008` and `2097152` in order. Keep `--tokens 4194304` fixed. [Full attention at 4M remains unverified.](status-attention.md)

<details>
<summary>Inspect a saved reference checkpoint</summary>

Run after the first reference layer has been saved and before the runner removes the final hidden file. This reads the checkpoint without modifying it.

```bash
python experiments/attention_evidence.py --directory results/checked-4m \
  --through 1310720 --checkpoint results/checked-4m/state-1310720
```

[Example inspection at layer 11](../runs/research/inspect-1310720-layer-11.json) · [Checkpoint journal](../runs/research/journal-1310720-layer-11.json)

</details>

### How to check intermediate hidden rows

The main run compares K/V at every layer and raw hidden rows after layer 28. An [optional CPU check](../experiments/hidden_layers.py) also compares the hidden rows after layers 1–27. Each layer has two new 131,072-row segments. The check excludes the 43 prompt and generation rows from those segment digests, but includes them when verifying the checkpoint file.

Start the command below in a second terminal before the reference finishes layer 1 at the chosen boundary. This example checks the extension from 1,835,008 to 2,097,152. Use a separate sample directory for each run and boundary.

```bash
python experiments/hidden_layers.py --directory results/checked-4m --through 2097152 \
  --checkpoint results/checked-4m/state-2097152 --samples results/layers-2097152
```

The command reads each completed checkpoint before the next layer replaces it. It saves only digests. If a layer was missed, the final cache cannot recover that measurement. After the main run verifies the boundary, repeat without `--checkpoint` to check every journal against the completed reference and print the report.

```bash
python experiments/hidden_layers.py --directory results/checked-4m --through 2097152 \
  --samples results/layers-2097152
```

## Verify the 4M input without a model forward pass

| Input audit | Measured |
|---|---:|
| [Token IDs matched in order](../runs/research/inputs-4194304.json) | **4,194,304 / 4,194,304** |
| Files tokenized / pages decoded | 961 / 64 |
| Token tape | 2,930,444 bytes |
| [Wall time / process peak](../runs/research/inputs-4194304.time) | 10.50 s / 0.168 GB |

The [input audit](../experiments/attention_inputs.py) decodes the archive separately and retokenizes installed Transformers 5.25.0 Python files in sorted order. It checks all IDs, including the truncated final file. It runs automatically during the anchored build. Once the tape exists, repeat it independently with the same model and package versions.

```bash
python experiments/attention_inputs.py --directory results/checked-4m/cache \
  --out results/repeated-input-check.json
```

## Repeat the stock comparison

The [131,072-token table](benchmarks.md#stock-qwen-vs-kv-rebuild) uses a separate directory and 15 prompts placed within the configured limit. The full input tape has 4M IDs. This command builds through the first 131,072.

```bash
ref=runs/overnight/native-reference.json
python experiments/segmented_dense.py --native "$ref" --tokens 4194304 \
  --through 131072 --extrapolate --checkpoint-layers 4 --reserve-gb 24 \
  --directory results/stock-control --resume --out results/stock-build.json
python experiments/dense_batch.py --reference "$ref" --directory results/stock-control \
  --split-heads --direct --packed --out results/stock-query.json
```

[Original verification protocols, including custom token streams](https://github.com/enescingoz/kv-rebuild/blob/153b7a2621dc85942a43f899873cfa6dafefa942/docs/full_reference.md#try-a-private-token-stream)
