# Dense Qwen beyond a RAM-only cache

**1,048,576 tokens · 28 layers · 4.94 GB peak process footprint during prefill.** This is dense attention extended beyond the [configured 131,072 positions](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/main/config.json). The model still needed **30.06 GB of KV files**. The run took **4 h 35 min** on an M5 MacBook Air. No weights or rotary settings changed.

[All benchmarks](benchmarks.md) · [Side-by-side reader results](benchmarks.md#which-reader-helps) · [Reproduce](#reproduce)

## What was verified?

| Evidence | Result |
|---|---|
| Independent stock reference up to 131,072 | Every layer's K and V matched, along with 256 blocks of normalized hidden states and their last-position vocabulary scores |
| [Staged build through 1,048,576](../runs/overnight/million-build.json) | Same 28/28 layers and 256/256 checks in the native prefix |
| [Read the original last 512 tokens again at eight lengths](../runs/overnight/million-fork.json) | 8/8 matched the corresponding block's hidden states and logits from the staged build |
| Three new prompts at prefix 130,560 | All 12 greedy predictions and logits matched the stock reference |
| Three new prompts at prefix 1,048,064 | Measured from the archived prefix. Independent stock results are unavailable at this length |

We use the same BF16 tensor fingerprints as the [native control](dense_archive.md). Repeating the suffix checks an independent execution order and archive access. Both paths share the same historical K and V. The longer checks cannot establish accuracy on million-token tasks or equality to a native 4M model.

## Can we extend the archive?

**1,179,648 tokens · 33.82 GB of KV on disk.** The [append experiment](../runs/overnight/million-extension.json) added 131,072 new positions to the 1,048,576-token build. This covers **28.125%** of the target length. The independent stock comparison still stops at 131,072.

- Recompute the last 8,192 positions as an overlap check. All 28 layers produced the stored K and V again. The previous final block's normalized hidden states and last logits also matched.
- Append just the 3.76 GB of new KV. Reopen both segments, replay the last 512 tokens and compare the final block. Its hidden and score fingerprints matched the append run.
- Appending took 76.4 minutes. Checking the reopened suffix took another 64.1 s after opening. The [append process](../runs/overnight/million-extension.time) peaked at **3.44 GB**. The earlier build peaked higher.
- A [short control](../runs/overnight/extension-control.json) extended the 131,072-token cache by 4,096 tokens. The same checks passed with 1,024 positions of overlap. We also compared all 117,440,512 appended bytes with the corresponding slices from the independent million-token build. All 56 arrays matched.

## What occupies memory?

| Peak process footprint | 131,072 positions | 1,048,576 positions |
|---|---:|---:|
| Build, resident weights and one KV layer | [4.26 GB](../runs/overnight/native-build.time) | — |
| Build, one decoder layer at a time | [1.27 GB](../runs/overnight/staged-native.time) | [4.94 GB](../runs/overnight/million-build.time) |
| Reopen, separate branches and suffix checks | [1.65 GB](../runs/overnight/staged-native-fork.time) | [5.58 GB](../runs/overnight/million-fork.time) |
| Full KV on disk | 3.76 GB | 30.06 GB |
| Last restart checkpoint | 0.40 GB | 3.22 GB |
| Temporary hidden states on disk | — | 0.81 GB |

- **Build.** Embed the prompt in blocks of 512. Load one decoder layer at a time. That layer visits every block in order with stock causal attention. Save its KV to disk, retain the output hidden vectors and release the layer. The million-token run kept 262,144 positions of intermediate vectors in a scratch file. A restart checkpoint every seven layers can briefly require space for two checkpoints.
- **Reopen.** Load only the required prefix at each layer, then append the question. New branches retain their own suffix KV and cannot modify the archived prompt. This skips historical model processing. Each generated token still reads the entire archived prefix.
- **Accounting.** Decimal GB from macOS `/usr/bin/time -l` peak footprint. This is per process. MLX peak allocation alone would undercount memory, particularly on the separate-branch test. The machine also caches files outside the process.

## What helps with latency?

Batch requests for different positions on the same history. Keep each branch's original matrix shape, RoPE offset and private suffix. At each layer and step, load through the longest requested prefix once and expose only the appropriate slice to each branch. Every query still performs dense attention over its own prefix.

| Four predicted tokens each | [15 native branches](../runs/overnight/native-batch.json) | [6 branches, including three near 1M](../runs/overnight/million-batch.json) |
|---|---:|---:|
| [Separate](../runs/overnight/native-serial.json) / [batched](../experiments/dense_batch.py) time | 55.45 / 18.25 s | 168.51 / 80.97 s |
| Total speedup | 3.04× | 2.08× |
| Logical KV reads, separate / batched | 115.39 / 14.97 GB | 405.52 / 120.20 GB |
| [Batch peak](../runs/overnight/native-batch.time) | 1.36 GB | [4.89 GB](../runs/overnight/million-batch.time) |
| Predictions and score fingerprints matched | 60/60 against stock | 24/24 against separate branches |

These are total times, including the decoder weight reads, excluding model setup and archive validation. First-token latency can get worse. The mixed batch returned its first predictions after 28.89 s. Near 1M, individual requests took a median 14.94 s for one prediction and 50.31 s for four. Logical read volume can exceed physical disk traffic when the OS caches pages. Run-to-run timings on a shared laptop vary.

## One KV head at a time

The [split reader](../experiments/dense_heads.py) executes all 28 layers. Each of Qwen’s two KV heads serves six query heads. We keep the stock projections, process each group separately and join the outputs before the output projection. For each shared read, the longest prefix goes first. A branch may replace only the suffix of its own temporary buffer. The cache files remain unchanged.

| Same four predictions per branch | [15 stock-range branches](../runs/overnight/native-heads.json) | [6 branches including three near 1M](../runs/overnight/million-heads.json) |
|---|---:|---:|
| Batch peak, both KV heads → one | 1.36 → [0.95 GB](../runs/overnight/native-heads.time) | 4.89 → [2.07 GB](../runs/overnight/million-heads.time) |
| Batch time, both heads → one | 18.25 → 15.96 s | 80.97 → 72.06 s |
| First prediction for the split batch | 7.32 s | 29.91 s |
| Predictions, hidden and logits digests | 60/60 matched stock | 24/24 matched the earlier dense run |
| Logical KV reads per split batch | 14.97 GB | 120.20 GB |

These numbers cover **query processes** with prebuilt archives. The 0.95 GB run uses 3.76 GB of KV files plus the model checkpoint. The 2.07 GB run uses 30.06 GB of KV files plus the checkpoint. Opening and verifying the files took another 1.39 s and 11.57 s respectively. We measured total throughput on a shared laptop. No speedup is guaranteed for a new prompt.

### One question at a time

With one head at a time, the same 15 native branches took [39.31 s](../runs/overnight/native-single.json) in series and 15.96 s together. The six mixed-length branches took [112.83 s](../runs/overnight/million-single.json) in series and 72.06 s together. All scores matched the same references. Each standalone branch still needs four full prefix reads to predict four tokens.

| Median of three individual prompts | Prefix 130,560 in the native archive | Prefix 1,048,064 in the extended range |
|---|---:|---:|
| First prediction | 1.29 s | 11.71 s |
| Four predictions | 4.18 s | 33.98 s |
| Process peak across all individual prompts | [1.04 GB](../runs/overnight/native-single.time) | [2.14 GB](../runs/overnight/million-single.time) |
| Open and validate once, outside query timing | 1.41 s | 11.07 s |

All batches and individual queries reused an existing archive. With the same BF16 layout, a single 4,194,304-token prefix read would be **120.26 GB**. The split lowers peak RAM while leaving this volume unchanged.

## Does mapping the KV files help?

The [memory-mapped reader](../runs/overnight/million-mapped.json) maps one contiguous head at a time. All eight suffix checks and all 24 predicted tokens, hidden and vocabulary-score fingerprints agreed with the separate buffered run. An earlier strided version was stopped early because even a short branch took over 100 seconds.

| Same six branches, one at a time | Buffered | Mapped |
|---|---:|---:|
| Peak process footprint | 5.58 GB | [3.19 GB](../runs/overnight/million-mapped.time) |
| Median first prediction near 1M | 14.94 s | 49.47 s |
| Median four predictions near 1M | 50.30 s | 182.58 s |
| All six, excluding setup and suffix checks | 168.51 s | 578.46 s |

Both used the same 2.76 GB of peak MLX allocations. This is why we report process footprint separately. These measurements do not include system-wide disk cache usage.

## Can a small draft save reads?

We tried one round of [speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html) with the same model restricted to the last 512 tokens as the draft. It proposes three tokens. The [verifier](../experiments/dense_draft.py) reads each layer once for the four scores and keeps the original matrix shapes. At the first error, it truncates the speculative KV and continues from the dense correction.

| Four predictions per prompt | [15 native prompts](../runs/overnight/native-draft.json) | [6 prompts including three near 1M](../runs/overnight/million-draft.json) |
|---|---:|---:|
| Draft tokens accepted | 22/45 | 5/18 |
| Verified score vectors matching the reference | 60/60 | 24/24 |
| Logical KV reads | 67.54 GB | 386.81 GB |
| Total time, separate / with draft | 55.45 / 48.02 s | 168.51 / 193.61 s |
| Peak process footprint with draft | [3.68 GB](../runs/overnight/native-draft.time) | [5.33 GB](../runs/overnight/million-draft.time) |

No proposed tokens survived at the three near-million prefixes. This version missed both the latency and the memory target there. Timers include proposing and verifying, exclude setup and use a single run per setting.

## Reproduce

### Stock comparison at 131,072 tokens

Run the [native reference and resident-weight build](dense_archive.md#reproduce) first. Keep the resulting `results/dense-cache` for the query tests. Use a fresh `results/staged-native` directory for the 1.27 GB build. The two builds each write 3.76 GB of KV. This comparison can run independently of the million-token experiment.

```bash
ref=results/native-reference.json
/usr/bin/time -l -o results/staged-native.time python experiments/staged_dense.py --native "$ref" \
  --directory results/staged-native --resume --out results/staged-native.json
/usr/bin/time -l -o results/staged-native-fork.time python experiments/staged_fork.py --native "$ref" \
  --build results/staged-native.json --directory results/staged-native \
  --out results/staged-native-fork.json

/usr/bin/time -l -o results/native-heads.time python experiments/dense_batch.py \
  --reference "$ref" --directory results/dense-cache --split-heads --out results/native-heads.json
/usr/bin/time -l -o results/native-single.time python experiments/dense_batch.py \
  --reference "$ref" --directory results/dense-cache --split-heads --serial --out results/native-single.json
```

### Additional controls at native length

```bash
python experiments/dense_batch.py --reference "$ref" --directory results/dense-cache \
  --serial --out results/native-serial.json
python experiments/dense_batch.py --reference "$ref" --directory results/dense-cache \
  --out results/native-batch.json
python experiments/dense_draft.py --reference "$ref" --directory results/dense-cache \
  --out results/native-draft.json
python experiments/dense_extend.py --base results/staged-native --build results/staged-native.json \
  --directory results/control --add 4096 --recheck 1024 --out results/extension-control.json
```

### Million-token build, readers and append

Allow about 40 GB of free disk space for the build plus 3.76 GB for the append. Keep the generated files private. Use fresh directories for both writes.

```bash
ref=results/native-reference.json
/usr/bin/time -l -o results/million-build.time python experiments/staged_dense.py --native "$ref" \
  --tokens 1048576 --spill 262144 --extrapolate --resume \
  --directory results/million --out results/million-build.json
/usr/bin/time -l -o results/million-fork.time python experiments/staged_fork.py --native "$ref" \
  --build results/million-build.json --directory results/million --out results/million-fork.json
/usr/bin/time -l -o results/million-batch.time python experiments/dense_batch.py \
  --reference results/million-fork.json --directory results/million --out results/million-batch.json
/usr/bin/time -l -o results/million-heads.time python experiments/dense_batch.py \
  --reference results/million-fork.json --directory results/million \
  --split-heads --out results/million-heads.json
/usr/bin/time -l -o results/million-single.time python experiments/dense_batch.py \
  --reference results/million-fork.json --directory results/million \
  --split-heads --serial --out results/million-single.json
/usr/bin/time -l -o results/million-mapped.time python experiments/staged_fork.py --native "$ref" --mapped \
  --build results/million-build.json --directory results/million --out results/million-mapped.json
/usr/bin/time -l -o results/million-draft.time python experiments/dense_draft.py \
  --reference results/million-fork.json --directory results/million --out results/million-draft.json
/usr/bin/time -l -o results/million-extension.time python experiments/dense_extend.py \
  --base results/million --build results/million-build.json \
  --directory results/extension --out results/million-extension.json
```

Reissue an interrupted build command with `--resume` to continue from the last checked layer checkpoint. The build checks input, model, runtime and intermediate tensor digests before reusing work.
