# Full attention with the KV cache on disk

**At 1,310,720 input tokens, Qwen used 2.25 GB of peak process RAM for inference.** The reader loaded weights one layer at a time and read the two KV heads separately. It matched all 12 tested predictions without running the model over the original input again.

[Results](#dense-extensions-beyond-the-1m-anchor) · [Reproduce](#run-a-checked-build-with-one-command) · [4M status](status-attention.md) · [Failure cases](attention_checks.md)

## Dense extensions beyond the 1M anchor

| Prefix | Peak build | Packed K/V | Peak reader | First prediction | Four predictions | Reader process |
|---:|---:|---:|---:|---:|---:|---:|
| [1,310,720](../runs/research/seg-1310720.json) | 1.69 GB | 28.20 GB | [2.25 GB](../runs/research/probe-1310720-after.time) | [11.31 s](../runs/research/probe-1310720-after.json) | 29.25 s | 121.40 s |

- **RAM** · Keeping the BF16 weights and KV in memory would require an estimated **40.67 GB** before runtime overhead. The reader peaked at [2,246,739,840 bytes](../runs/research/probe-1310720-after.time), including runtime and excluding the OS file cache.
- **Disk** · Each prediction read **28.20 GB** of packed KV. That expands to 37.58 GB of BF16 data across the layers. Physical SSD traffic depends on caching.
- **Time** · First and four prediction times are medians across three prompts. Setup includes opening the archive and checking the last 512 rows.
- **Build** · The [external clock](../runs/research/seg-1310720.time) reported 357.45 s and the builder reported 19,116.68 s. A [monitoring gap](../runs/research/seg-1310720-monitor.json) leaves the discrepancy unresolved. We omit that duration from totals and report the higher observed peak.

### What matched?

| Reference boundary | K/V digests | New final rows | Greedy IDs | Prompt hidden values | Logits | Reference peak |
|---|---:|---:|---:|---:|---:|---:|
| [After 1,310,720](../runs/research/attention-1310720.json) | [56/56](../runs/research/audit-1310720.json) | [262,144/262,144](../runs/research/hidden-1310720.json) | 12/12 | 66,048 | 1,823,232 | [2.36 GB](../runs/research/audit-1310720.time) |

Three prompts began **after the entire prefix**. Each generated four tokens. We compared every chosen ID and SHA-256 digests of the BF16 hidden states and vocabulary scores. Six of the 12 predictions were double newlines. Matching the reference establishes numerical agreement on these prompts. [Useful answers require separate tests](status-memory.md).

<details>
<summary>See the actual predictions and bytes read</summary>

### What did Qwen generate after 1,310,720 tokens?

We decoded the [recorded token IDs](../runs/research/probe-1310720-after.json) individually. The second prompt begins with an end-of-text prediction. The benchmark always takes four steps, even after that token.

```text
Prompt 1  [" the", "\n\n", "f", "\n\n"]
Prompt 2  ["<|endoftext|>", "\n\n", "``", "\n\n"]
Prompt 3  ["\n\n", "``", "\n\n", "``"]
```

| Prefix | Weights + KV in RAM, estimated | Packed bytes per prediction | Decoded bytes per prediction | Open | Check final block | Three prompts |
|---|---:|---:|---:|---:|---:|---:|
| After 1,310,720 tokens | 40.67 GB | 28,202,447,660 | 37,580,963,840 | 13.51 s | 19.72 s | 87.32 s |

</details>

### Two independent builds at 1,048,576 tokens

1. **Check the base model.** At 131,072 positions, compare against [stock MLX-LM](benchmarks.md#stock-qwen-vs-kv-rebuild). Longer inputs extrapolate Qwen’s original rotary positions, with no scaling or sliding window.
2. **Build the anchor twice.** The [two-head build](../runs/overnight/million-build.json) and [split-head build](../runs/research/seg-1048576.json) agreed on all 56 K/V digests. The original million-token run sampled the hidden states at eight block ends.
3. **Check predictions.** At 524,288, 786,432 and 1,048,576 tokens, the [independent decoder](../runs/research/prefix-audit-1048576.json) matched 36/36 token IDs, 198,144 hidden values and 5,469,696 logits.
4. **Extend the checked prefix.** The [reference](../experiments/streamed_reference.py) validated the anchor, reused its KV and recomputed the next 262,144 positions with both heads together. We checked [every new final hidden row](../runs/research/hidden-1310720.json) and [all 560 stored KV digests](../runs/research/readback-1310720.json) across ten segments.

The [chain report](../runs/research/chain-1310720.json) identifies which prefix was reused. Both implementations use the same BF16 checkpoint and MLX kernels.

## Check the published results

Use Python 3.11+ from the repository root. This checks the saved records without running inference.

```bash
python3 experiments/attention_evidence.py --directory runs/research --through 1310720
```

Expect `reader_passed` to be true and `full_4m_reader_passed` to be false.

## Run a checked build with one command

Complete the [Apple Silicon setup](method.md#reproduce). The disk codec also needs a C11 compiler such as Apple Clang. Use a fresh private output directory for each independent build.

**Start small** with a 3,072-token run. The [published check](../runs/research/dense-run-small.json) matched 12 predictions at each of two boundaries.

```bash
python experiments/dense_run.py --directory results/checked-small \
  --native runs/research/stock-1024.json --tokens 3072
```

**Repeat the 1.31M result.** This prepares the 4M input but stops computation and verification at 1,310,720. Budget 28.20 GB for KV at this stop, plus scratch space, model files and the 24 GB free-space reserve.

```bash
python experiments/dense_run.py --directory results/checked-4m \
  --native runs/overnight/native-reference.json --tokens 4194304 \
  --anchored --through 1310720 --reserve-gb 24
```

Review `results/checked-4m/summary.json` and run the evidence check above with `--directory results/checked-4m`. The [runner](../experiments/dense_run.py) rebuilds the split-head cache and checks the published stock and million-token references.

### Pause and resume

- To stop early, press **Ctrl+C once** and let the process exit. Keep the entire output directory. Repeat the same command to resume. An unfinished layer or reader may run again.
- For the next milestone, change `--through` to `1572864`. Continue in increments of 262,144. Keep `--tokens 4194304` fixed.
- To continue through 4M, omit `--through 1310720`. Allow several days and roughly **90 GB** for packed KV alone, plus scratch and the reserve. [The whole-model 4M result is pending](status-attention.md).

<details>
<summary>Inspect a saved reference checkpoint</summary>

Run after the first reference layer has been saved and before the runner removes the final hidden file. This reads the checkpoint without modifying it.

```bash
python experiments/attention_evidence.py --directory results/checked-4m \
  --through 1310720 --checkpoint results/checked-4m/state-1310720
```

[Example inspection at layer 11](../runs/research/inspect-1310720-layer-11.json) · [Checkpoint journal](../runs/research/journal-1310720-layer-11.json)

</details>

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
