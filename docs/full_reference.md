# Checking predictions after every input token

**Where does the prompt start?** The [earlier benchmark](segmented_dense.md) reserved the final 512 positions for prompts. The new `--after` option appends each question after the last archived token. With a 262,144-token input, the first new token has zero-based position 262,144.

[Benchmarks](benchmarks.md) · [Independent reference](../experiments/full_reference.py) · [Packed reader](../experiments/packed_probe.py) · [Reproduce](#reproduce)

## What would count as a 4M result?

Report three outcomes separately. A test can pass one and fail the others.

| Question | Required evidence |
|---|---|
| Can we reproduce full attention? | Recover all **4,194,304** input IDs. Verify both KV tensors at **all 28 layers** against an independent construction. Start the three fixed prompts after the last input. Match the greedy IDs and the BF16 hidden-state and vocabulary-logit digests at each of four steps per prompt. |
| Can it fit and respond? | Report each build and query process peak separately. Target **under 5.00 GB** per process on the Air. Report warm single-request time to first prediction and subsequent rate separately. Targets are **under 2 s** and **at least 1 token/s**. |
| Can it answer correctly? | Test answers, time cutoffs, contradictions, citations and missing evidence [separately](time_memory.md). The reference model can itself give the wrong answer. |

- **Reference** · Frozen BF16 Qwen2.5-1.5B and original causal attention, 512-row prefill, RoPE base 1,000,000 with no scaling or sliding window. Beyond the [configured 131,072 positions](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/main/config.json) this is extrapolation. Report the verified anchor and the number of newly computed positions for any chained comparison. A from-zero reference must recompute the entire input independently.
- **Agreement** · L0 requires the full checks above on the audited sample. L1 means only the greedy IDs matched on a stated suite. L2 covers approximate runs. Neither a matching ID nor a lossless token archive proves identical logits. A sample cannot guarantee future queries.
- **Memory** · Measure the macOS peak process footprint with `/usr/bin/time -l` in decimal GB. Include staged weights and scratch buffers. Report file storage and validation overhead separately. This measure excludes system-wide file caching and other processes. Report every resumed run and any missing peaks.
- **Latency** · Use the median over individual requests after opening and verifying the cache. Include layer loading, KV reads, attention and scoring. The decoder can skip historical prefill while still reading the entire KV cache per step. Give cold setup time and read volume separately.

### How much work remains after 1M?

Each head has `n × (n + 1) / 2` permitted causal pairs. Increasing the prefix from 1,048,576 to 4,194,304 means about **16×** as many pairs. This measures attention work, not project completion.

- **Build scenarios** · The [first eight segments](../runs/research/seg-1048576.json) recorded 24,033 seconds across their layer passes. Applying that average time per pair to the additional pairs gives **100 hours**. Using just the final 131,072 positions gives **146 hours**. These are illustrations, not a deadline. GPU contention, fixed costs and sleep affect elapsed time. The independent verifier adds work.
- **Read budget** · Keeping the same bytes per position would take **90.25 GB** on disk at 4M. A full scan in two seconds would need **45.12 GB/s** of effective throughput before any extra work. The [524K read-ahead experiment](scaling.md#how-far-is-one-token-per-second-at-4m) measured 5.88 GB/s during generation. Different setups can have different rates.
- **Audit** · Run `python3 experiments/test_research_results.py SegmentControls.test_million_token_scaling_costs` to recompute the scenarios and check the 1M prediction records.

## Run a checked build with one command

On Apple Silicon, follow the [environment setup](../README.md) first. [The runner](../experiments/dense_run.py) takes a stock reference, builds a new packed archive, then runs a split-head reader and an independent two-head reference after each extension. Try this small run first.

```bash
python experiments/dense_run.py --directory results/checked-small \
  --native runs/research/stock-1024.json --tokens 3072
```

The [small run](../runs/research/dense-run-small.json) matched **12/12** predictions at 2,048 tokens and **12/12** at 3,072. Each comparison covered 1,823,232 logits and 66,048 hidden values. The largest of ten measured child processes peaked at **1.20 GB**. Repeating the command reused the saved results and reproduced the same summary bytes.

For the **4M experiment** use a fresh directory. Budget roughly 90 GB for packed K/V plus scratch space and the 24 GB reserve. Allow several days. See [the latest verified boundary](status-attention.md) before quoting any results.

```bash
python experiments/dense_run.py --directory results/checked-4m \
  --native runs/overnight/native-reference.json --tokens 4194304 --anchored --reserve-gb 24
```

- **Anchor** · Rebuild the first 1,048,576 positions. Check the 131,072 stock control and the [pinned full-width build](../runs/overnight/million-build.json). Independently check 12 predictions apiece at 524,288, 786,432 and 1,048,576. The historical anchor has sampled hidden checks. The reproduction uses the same split reader throughout, including the early prefixes where the original run used different I/O settings.
- **Extensions** · In each of 12 [links](../experiments/reference_chain.py), validate the previous K/V before reuse. Recompute the next 262,144 positions with the stock decoder blocks and both heads. Compare 56 cumulative K/V digests, [every new final hidden row](../experiments/hidden_audit.py) and 12 predictions after the entire prefix. Reusing a checked prefix differs from recomputing the full reference from zero.
- **Stored bytes** · At 1,310,720, 2,097,152, 3,145,728 and 4,194,304 positions, [decode the packed files](../experiments/history_readback.py) and compare cumulative K/V hashes for every 131,072-position segment. The last check requires all 1,792 hashes.
- **Reader** · Stage weights and load one K/V head at a time. Each prediction reads all packed K/V. The three prompts do no historical prefill. A separate 512-row control checks the last block.
- **Restart** · Add `--through 1310720` to stop after the first link. Remove it or raise it in steps of 262,144 to continue. Keep the same input, environment, directory, receipts and timings. The runner checks each saved report before reuse. Keep the directory private because it contains source tokens, state and local paths.
- **Reports** · `summary.json` separates the largest build or reader peak from the peak across all child processes, including verification. The supplied stock run, Python launcher, filesystem cache and disk space are separate.

To audit the saved extensions and timings without the model, specify the last **completed** boundary. The [report checker](../experiments/attention_evidence.py) separates reader peaks from build and validation peaks. It exits with an error for missing measurements or a reader peak of 5 GB or more. Earlier stops cannot pass the full 4M check.

```bash
python experiments/attention_evidence.py --directory results/checked-4m --through 4194304
```

### Pause and resume

- **Stop at a milestone** · Start the anchored command above with `--through 1310720`. For the next session, use the same directory and change the stop to `1572864`. Keep `--tokens 4194304` constant.
- **Stop sooner** · In the terminal running the public command, press Ctrl+C once and wait for it to exit. The builder and reference save each completed layer. An unfinished layer or interrupted reader may run again. A sleeping Mac makes no progress until it wakes.
- **Resume** · If the process is still alive after wake, let it continue. Otherwise repeat the command. Keep all local files in the run directory, including hidden rows, manifests, timings and receipts. Git contains the reports only.

To inspect a saved reference during a run, use a second terminal. This reads the private state without changing it. Run after the first layer has been saved and before the runner retires the final hidden file.

```bash
python experiments/attention_evidence.py --directory results/checked-4m \
  --through 1310720 --checkpoint results/checked-4m/state-1310720
```

The [sample inspection](../runs/research/inspect-1310720-layer-11.json) matched 805,438,464 bytes of hidden rows to the [layer 11 journal](../runs/research/journal-1310720-layer-11.json). This confirms the saved restart point. Final predictions still require all 28 layers and the comparison steps.

### Verify the 4M input without a model forward pass

| Input audit | Measured |
|---|---:|
| [Token IDs matched in order](../runs/research/inputs-4194304.json) | **4,194,304 / 4,194,304** |
| Files tokenized / pages decoded | 961 / 64 |
| Token tape | 2,930,444 bytes |
| [Wall time / process peak](../runs/research/inputs-4194304.time) | 10.50 s / 0.168 GB |

The [independent decoder](../experiments/attention_inputs.py) reads the 64 bzip2 pages directly, checks their offsets and checksums, and compares every ID against the sorted Python files in Transformers 5.25.0. Each file is tokenized separately with the Qwen tokenizer and no added special tokens. The final file is truncated at the target. The audit also checks the stock, 1M and 12 extension input fingerprints. It imports neither MLX nor the archive writer.

The anchored command runs this once, as soon as the complete tape is available. To repeat just that check, use the command below with a fresh output file. The tape already exists during the build. K/V coverage and predictions are separate checks.

```bash
python experiments/attention_inputs.py --directory results/checked-4m/cache \
  --out results/repeated-input-check.json
```

## Dense extensions beyond the 1M anchor

**1,310,720 positions verified.** The two-head reference checked the [1,048,576-position anchor](../runs/overnight/million-build.json) before reusing it. It recomputed the next 262,144 positions independently. The original prefix has sampled hidden checks. Each extension checks every new final hidden row. [Latest status](status-attention.md)

| Reference boundary | K/V digests | New final rows | Greedy IDs | Prompt hidden values | Logits | Reference peak |
|---|---:|---:|---:|---:|---:|---:|
| [After 1,310,720](../runs/research/attention-1310720.json) | [56/56](../runs/research/audit-1310720.json) | [262,144/262,144](../runs/research/hidden-1310720.json) | 12/12 | 66,048 | 1,823,232 | [2.36 GB](../runs/research/audit-1310720.time) |

- **Exactness** · Both tensors matched at every layer. Three prompts started after the whole prefix. At all four steps per prompt we compared the greedy ID and SHA-256 digests of the BF16 normalized hidden rows and vocabulary logits. This tests those predictions on extrapolated positions.
- **Answer quality** · At 1,310,720 positions the 12 predictions contained only five distinct token IDs. Six were double newlines. These four-step continuations demonstrate numerical agreement. They provide no evidence of reliable answers about the entire history.
- **Reference** · The first [link](../runs/research/chain-1310720.json) used the original decoder blocks and both K/V heads together. Its process took 10,947.30 s. It shared checked anchor data with the reader. This run did not independently recompute the first million positions from zero.
- **Recheck the saved evidence** · Run `python3 experiments/attention_evidence.py --directory runs/research --through 1310720` with the standard library. The checker verifies file relationships and reported measurements. The [anchored command](#run-a-checked-build-with-one-command) reruns inference.

| Prefix | Peak build | Packed K/V | Peak reader | First prediction | Four predictions | Reader process |
|---:|---:|---:|---:|---:|---:|---:|
| [1,310,720](../runs/research/seg-1310720.json) | 1.69 GB | 28.20 GB | [2.25 GB](../runs/research/probe-1310720-after.time) | [11.31 s](../runs/research/probe-1310720-after.json) | 29.25 s | 121.40 s |

- **RAM comparison at 1,310,720** · A resident BF16 cache needs 28 layers × 2 KV heads × 128 values × 2 tensors × 2 bytes = 28,672 bytes per token. Adding the [3,087,428,608 weight bytes](../experiments/test_results.py) gives 40,668,392,448 bytes (**40.67 GB**) before runtime overhead. This is an estimate. The staged reader’s [measured peak](../runs/research/probe-1310720-after.time) was 2,246,739,840 bytes (**2.25 GB**) including runtime, excluding the system file cache.
- **Reader** · Medians over three individual prompts with four predictions each. Each prediction scans all packed K/V. At 1,310,720 positions that is 28,202,447,660 packed bytes, or 37,580,963,840 decoded bytes. Physical disk traffic may differ.
- **Disk integrity** · At 1,310,720 positions [560/560 digests](../runs/research/readback-1310720.json) matched after decoding all ten segments. The CPU check [peaked at 0.33 GB](../runs/research/readback-1310720.time). It compares the stored files with the original builder and is independent of the subsequent two-head prediction check.
- **Setup** · The reader process includes opening and validating the archive (13.51 s), replaying the final 512 rows as a separate control (19.72 s), and all three prompts (87.32 s). Each prompt starts at position 1,310,720 and skips historical prefill.
- **Build measurements** · The [external log](../runs/research/seg-1310720.time) says 357.45 s. The builder recorded 19,116.68 s internally, including 19,087.71 s across 56 layer passes. [Monitoring intervals](../runs/research/seg-1310720-monitor.json) span 46,624 s with a 27,494 s gap. The cause is undetermined. We exclude the conflicting external time from cumulative build totals. The table uses the higher of two peak measurements, 1,693,223,024 bytes at a checkpoint and 1,688,389,192 bytes at process exit.

## How can we check an entire prefix?

1. **Run the reader first.** A new process verifies the token archive, reloads the final 512 positions for a consistency check and runs three separate four-step greedy continuations from the complete cache. No earlier transformer pass is repeated for these questions. Each prediction reads the full KV prefix.
2. **Build a reference separately.** In the from-zero mode, regenerate all input IDs from source. Load MLX-LM's original Qwen decoder blocks in order with a regular, two-head `KVCache`. Compute every 512-position block with the original causal mask. This process receives no packed files, saved hidden states or historical KV. It compares both KV digests at every layer and the normalized final block and its last-position logits.
3. **Check every step.** To avoid storing a second full cache, evaluate each proposed continuation one layer at a time. The reference gets the question and the earlier proposed IDs as inputs. It computes the argmax, all vocabulary scores and normalized hidden states itself. The first prediction depends only on the question and prefix. Every subsequent step is valid only if all earlier choices matched. A single mismatch fails the run.
4. **Optional extension.** A later audit can load an earlier prefix from disk when all 56 decoded tensors match a separate full-width reference. The script checks each tensor before use and recomputes every new position. An anchored audit depends on the earlier reference. Its report gives the anchor hash and the number of new positions.

The verifier checks agreement with **MLX-LM on the same device and precision**. Both paths use MLX kernels and the same BF16 checkpoint. Agreement says nothing about whether the generated text answers a question correctly.

**Larger test.** The [262,144-token audit](extended_cache.md#independent-check) recomputed the full prefix from the original source and matched every layer and sampled prediction under explicitly extrapolated positions.

## Does the verifier agree with an ordinary stock run?

| 2,048-token control | Compared with stock | Peak process |
|---|---|---:|
| [Stock run through 2,560](../runs/research/stock-2560.json) | Branch at 2,048 with ordinary MLX-LM cache | [3.77 GB](../runs/research/stock-2560.time) |
| [Packed reader after 2,048](../runs/research/probe-2048-after.json) | 12/12 predictions, hidden and logit fingerprints | [1.20 GB](../runs/research/probe-2048-after.time) |
| [Full-width reference from position zero](../runs/research/audit-2048.json) | Same 12/12 and all 28 layer hashes from the [2,048 control](../runs/research/segment-reference.json) | [1.10 GB](../runs/research/audit-2048.time) |
| [Anchor from stock at 1,024](../runs/research/stock-1024.json) | Supplies independent hashes of the first 1,024 positions | [3.71 GB](../runs/research/stock-1024.time) |
| [Full-width check from 1,024](../runs/research/audit-anchored.json) | Same 12/12 and all 28 layer hashes, 1,024 new rows | [1.09 GB](../runs/research/audit-anchored.time) |

## Stream hidden rows through disk

The [streaming verifier](../experiments/streamed_reference.py) keeps one 512-token hidden block in flight. It writes the next layer’s inputs to a private file while reading the previous layer’s output. It still runs both attention heads together in the original Qwen decoder. The optional `--direct` path synchronizes the GPU and writes new keys and values into preallocated BF16 storage.

| 2,048-token comparison | Prefix recomputed | KV layers | Predictions and scores | Peak process |
|---|---:|---:|---:|---:|
| [Original cache, streamed rows](../runs/research/disk-stock.json) | 2,048 | 28/28 | 12/12 | [0.74 GB](../runs/research/disk-stock.time) |
| [Direct writes](../runs/research/disk-direct.json) | 2,048 | 28/28 | 12/12 | [0.74 GB](../runs/research/disk-direct.time) |
| [Direct writes, 1,024-token anchor](../runs/research/disk-anchor.json) | 1,024 | 28/28 | 12/12 | [0.74 GB](../runs/research/disk-anchor.time) |

Both from-zero runs produced the same digest over the entire final hidden file, including all three continuations. The anchored run checked the first 1,024 positions against separate stock fingerprints. It stores only the new hidden rows. All three matched the earlier from-zero verifier. At 4M the [two-head memory test](first_layer.md#can-both-heads-fit-at-4m) covers **one layer only**.

- **Scratch space** · Allow two files of 3,072 bytes per new position, plus branch rows and metadata. Each from-zero file here used 6,423,552 bytes. A full 4M pass from zero would need about 25.77 GB for two files, separate from the packed cache.
- **Resume** · Repeat an interrupted command unchanged. The verifier checks code and input fingerprints, the last completed layer and its saved rows. An interrupted layer is recomputed. Use a fresh directory for each configuration and keep hidden data private.
- **Independence** · Omit `--anchor` and `--directory` to recompute all positions. Anchored mode reads decoded prefix tensors from a packed archive and checks both heads against the designated control before use.

Use the build and probe from the example below. To capture each peak, prefix the command with `/usr/bin/time -lo results/NAME.time`.

```bash
python experiments/streamed_reference.py --build "$build" --probe "$probe" \
  --checkpoint results/stock-state --out results/disk-stock.json
python experiments/streamed_reference.py --build "$build" --probe "$probe" --direct \
  --checkpoint results/direct-state --out results/disk-direct.json
python experiments/streamed_reference.py --build "$build" --probe "$probe" --direct \
  --anchor results/stock-1024.json --directory results/segment-smoke \
  --checkpoint results/anchor-state --out results/disk-anchor.json
```

## Reproduce

Start with the [two-segment example](segmented_dense.md#reproduce). Use a separate output file for each run. Capture memory with `/usr/bin/time -l -o results/name.time` before each Python command on macOS.

```bash
for n in 1024 2560; do
  python experiments/dense_reference.py --tokens "$n" --steps 4 --out "results/stock-$n.json"
done
build=results/segment-smoke.json
probe=results/probe-2048-after.json
python experiments/packed_probe.py --build "$build" --directory results/segment-smoke \
  --after --out "$probe"
python experiments/full_reference.py --build "$build" --probe "$probe" --out results/audit-2048.json
python experiments/full_reference.py --build "$build" --probe "$probe" --anchor results/stock-1024.json \
  --directory results/segment-smoke --out results/audit-anchored.json
```

### Restart a long reference pass

Add `--checkpoint results/reference-state --checkpoint-layers 4` to the reference command. Repeat the command with the same input files after an interruption. The [checkpoint writer](../experiments/reference_checkpoint.py) saves the hidden rows for the active input and the three private continuations. Before resuming it verifies the implementation, input hashes, completed layer digests and saved rows. Use a separate private checkpoint directory for each prefix. A resumed process reports its own elapsed time and the depth it restored.

We tested this with the 2,048-token control. The [initial pass](../runs/research/checkpoint-2048.json) saved every seven layers and [peaked at 1.10 GB](../runs/research/checkpoint-2048.time). A [second process](../runs/research/restart-2048.json) reopened layer 28. It [peaked at 0.63 GB](../runs/research/restart-2048.time). Both reports contain the same layer fingerprints and predictions. To repeat this test, run the from-zero reference command twice with `--checkpoint results/private-check --checkpoint-layers 7` and a new report name each time.

Run `python3 experiments/test_research_results.py` to check the archived digests without loading the model. The [failure tests](../experiments/test_full_reference.py) cover wrong offsets, corrupted anchors, invalid extrapolation and changed early predictions.

## Try a private token stream

The [stock run](../experiments/dense_reference.py), [packed builder](../experiments/segmented_dense.py) and [full-width auditor](../experiments/full_reference.py) accept the same `--ids` file. Use raw little-endian unsigned 32-bit Qwen2.5 IDs, one per token, with no header. The scripts read the requested prefix and reject a short file. Keep inputs, caches and results private. Reports include hashes and generated token IDs.

This example uses the first 2,048 IDs and independently checks the standard prompts. Set `ids` to a file with at least that many IDs. To convert a short UTF-8 text with the base tokenizer, use the following local command.

```bash
mkdir -p results/private
ids=results/private/session.u32le
python - "$HOME/models/Qwen2.5-1.5B/tokenizer.json" my-text.txt "$ids" <<'PY'
import sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
values = tok.encode(Path(sys.argv[2]).read_text(encoding="utf-8"), add_special_tokens=False).ids
with open(sys.argv[3], "xb") as f:
    np.asarray(values, dtype="<u4").tofile(f)
print(len(values), "token IDs")
PY
root=results/private
python experiments/dense_reference.py --tokens 1024 --ids "$ids" --out "$root/native.json"
python experiments/segmented_dense.py --tokens 2048 --segment 1024 --ids "$ids" \
  --native "$root/native.json" --directory "$root/cache" --out "$root/build.json"
python experiments/packed_probe.py --directory "$root/cache" --build "$root/build.json" \
  --after --out "$root/after.json"
python experiments/full_reference.py --ids "$ids" --build "$root/build.json" \
  --probe "$root/after.json" --out "$root/check.json"
```

To ask your own question, rerun the probe with `--prompt`, a new output file and up to 64 steps. This is the base completion model. The separate audit compares only the three fixed prompts. The [private stream test](../experiments/test_private_stream.py) uses random IDs and checks that changing one source ID invalidates the comparison.

## Check several prefix lengths in one pass

**24/24 predictions and 3,646,464 logits matched by digest** in the [two-length pilot](../runs/research/prefix-audit-262144.json). The verifier used **[1.04 GB peak process memory](../runs/research/prefix-audit-262144.time)** and 15.41 s including opening and checks. The separate [262,144-token reference](../runs/research/audit-262144.json) computed every layer from position zero.

| After this many input IDs | Candidate process peak | Predictions checked | Hidden values checked |
|---|---:|---:|---:|
| [131,072](../runs/research/probe-131072-after.json) | [1.35 GB](../runs/research/probe-131072-after.time) | 12/12 | 66,048 |
| [262,144](../runs/research/probe-262144-after.json) | [1.39 GB](../runs/research/probe-262144-after.time) | 12/12 | 66,048 |

The two individual generation runs requested 101.53 GB of logical KV reads across the six questions. After file validation, the verifier read **5.64 GB** once to check the proposed IDs for all six questions. These are different tasks. The candidate cannot assume the next three generated IDs in advance. File checks, reopening the previous block and computing the reference are excluded from this byte comparison.

The [prefix auditor](../experiments/prefix_audit.py) accepts a full-width reference computed from position zero. Each layer reloads the two heads of K and V and verifies their entire byte sequences against that reference by digest. It then runs the original decoder block on three prompts at each length, longest first.

1. At each shorter length, trim the reference cache and verify both tensor digests against that prefix’s build. Discard the prompt suffix after every branch. Processing lengths in descending order protects the data still needed by later branches.
2. Compare the hidden states, full vocabulary logits and greedy predictions at each of four steps. Previous predicted IDs supply the inputs for subsequent steps. An incorrect first choice invalidates the whole check.
3. Require one complete read of the packed KV payload for the decoder, in addition to the integrity pass at open. This verifies proposed continuations. It does not make four unknown greedy predictions available in a single pass.

Run the [262,144-token reference](extended_cache.md#independent-check) from zero. Before extending the directory beyond 131,072, save a probe with the questions placed after that entire input. Even the first question here crosses the configured context limit.

```bash
dir=results/long
# At 131,072, before extending the cache
python experiments/packed_probe.py --directory "$dir" --build results/seg-131072.json \
  --after --extrapolate --uncached --out results/probe-131072-after.json

# After the 262,144-token build, probe and from-zero audit
python experiments/prefix_audit.py --directory "$dir" --extrapolate \
  --control results/audit-262144.json \
  --pair results/seg-131072.json results/probe-131072-after.json \
  --pair results/seg-262144.json results/probe-262144-after.json \
  --out results/prefix-audit-262144.json
```

## Can correct token choices hide numerical errors?

**Yes. All 26 next-token IDs matched even when six complete logit vectors differed.** The mismatches occurred on six-, seven- and eight-token prompts. Earlier tests used different widths and missed this case.

| Qwen2.5-1.5B BF16 on M5 | Previous split reader | Current split reader |
|---|---:|---:|
| Attention output scalars differing across 117 shapes | 14,705 / 2,087,424 | **0 / 2,087,424** |
| Whole-model next-token IDs matching | 26/26 | **26/26** |
| Whole-model normalized hidden tensors matching | 20/26 | **26/26** |
| Whole-model next-token logit vectors matching | 20/26 | **26/26** |

- **Why it happened** · Each KV head serves six query heads. At these widths, the [MLX 0.32.5 kernel selector](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/scaled_dot_product_attention.cpp#L38-L66) can choose split attention. Its [partition calculation](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/scaled_dot_product_attention.cpp#L1040-L1053) depends on the number of KV heads. Processing one group at a time can change floating-point rounding.
- **Fix** · For these widths and at least 128 total key positions, [the reader](../experiments/dense_heads.py) broadcasts the current head as two views and duplicates its six query heads. Keep only the first six outputs. Repeat for the other head. The archived KV format is unchanged.
- **Attention test** · Random BF16 inputs at nine prefix lengths from 64 to 131,072. Thirteen widths per prefix, covering 1 through 10, 31, 32 and 33. A separate unit test checks 127, 128 and 129 total keys.
- **Decoder test** · Independently prefill 2,048 tokens from position zero using stock MLX-LM decoder blocks. Verify all 28 layer KV digests. Append each width at two different text offsets as a separate prompt. Compare every normalized hidden value and all 3,950,336 next-token logits by digest. This tests one prediction per prompt. The random attention test has no decoder layers.
- **Scope** · Run this check again when the hardware or MLX version changes. These results do not establish all prompt widths or full-model equality at 4M.

[Raw comparisons](../runs/research/attention-widths.json) · [Peak process 1.24 GB](../runs/research/attention-widths.time) · [Experiment](../experiments/attention_widths.py)

After the [2,048-token control](#reproduce), run the following command.

```bash
/usr/bin/time -lo results/attention-widths.time python experiments/attention_widths.py \
  --directory results/segment-smoke --build results/segment-smoke.json \
  --control results/audit-2048.json --out results/attention-widths.json
```

## Checking the million-token reference before reuse

The [earlier full-width run](../runs/overnight/million-build.json) built 1,048,576 positions. Its [last three prompts](../runs/overnight/million-fork.json) started at 1,048,064. We now check three prompts **after all 1,048,576 positions**, plus the same test at 524,288 and 786,432.

| [Input check](../runs/research/million-input.json) | Observed |
|---|---:|
| IDs regenerated from Python and compared to the tape | 1,048,576 / 1,048,576 |
| Saved segment ends matched through 524,288 | 4/4 |
| Saved segment ends matched through 786,432 | 6/6 including the earlier four |
| New predictions verified in this step | 0 |
| [Process time and peak](../runs/research/million-input.time) | 6.47 s · 0.21 GB |

- The verifier checks the pinned report digest, its stock parent, the native 131,072-token prefix, the complete list of block ends and the recorded final 512-token replay at each requested length. It requires the earlier staged run to start at layer zero. That report predates source fingerprints. The file digest identifies the saved result.
- Input checks use the current model, configuration, MLX versions, source text and local tape. They do not check packed payloads or run the decoder. The six segment ends are sampled hidden-state and logit digests.
- **Build verified** · At 1,048,576 positions the split-head and earlier two-head producers agree on all 56 K and V digests and all eight sampled block outputs. The separate decoder check loads the archived values, recomputes the earlier prefix checksums and runs new continuations after each prefix.
- We use the original Qwen2.5-1.5B settings with RoPE base 1,000,000, no scaling and no sliding window. All three lengths exceed the configured 131,072 positions. Greedy prediction agreement measures numerical fidelity. Answer quality requires separate tests.

### Two independent builds at 1,048,576 tokens

| Measurement | [Staged two-head reference](../runs/overnight/million-build.json) | [Segmented, one head at a time](../runs/research/seg-1048576.json) |
|---|---:|---:|
| Positions | 1,048,576 | 1,048,576 |
| KV payload on disk | 30.06 GB | **22.56 GB** |
| Layer K and V fingerprints | Reference | **56/56** |
| Sampled block ends, one per 131,072 positions | Reference | **8/8** |

- **What matched** · Model, tokenizer input IDs, MLX versions, archive identity and configured position limit. Each sampled output includes the final normalized hidden block, last-position logits and greedy token. Run `PYTHONPATH=experiments python -m unittest test_prefix_audit` to compare the saved reports on macOS.
- **Process memory** · The [largest recorded build footprint](../runs/research/seg-1048576-peak.time) was **1.70 GB** during an interrupted process. The [final resume](../runs/research/seg-1048576.time) peaked at **1.62 GB**. These peaks exclude other concurrent jobs. Some earlier attempts lack timing logs.
- **Time** · The 224 completed layer passes sum to 24,033 seconds, about 6 h 41 min. This excludes repeated work after interruptions and time spent waiting or preparing checkpoints. Earlier segments predate source fingerprinting. The producer record marks 181 such layer passes.
- **Scope** · The original checkpoint is configured for 131,072 positions. The packed archive uses the original BF16 values with a lossless disk codec. The historical token tape, the KV files and peak RAM are three different measurements.

### Predictions after each verified prefix

**36/36 greedy predictions matched.** We also compared every vocabulary logit and every normalized hidden value produced for the prompts and continuation inputs, using SHA-256 on the BF16 bytes.

| Complete prefix | Greedy IDs | Logits compared | Hidden values compared |
|---|---:|---:|---:|
| [524,288](../runs/research/probe-524288-after.json) | 12/12 | 1,823,232 | 66,048 |
| [786,432](../runs/research/probe-786432-after.json) | 12/12 | 1,823,232 | 66,048 |
| [1,048,576](../runs/research/probe-1048576-after.json) | 12/12 | 1,823,232 | 66,048 |
| **Total** | **36/36** | **5,469,696** | **198,144** |

- **Independent history** · The original two-head staged run computed the full million-token prefix from source. The packed build computed the same prefix independently. The [verifier](../experiments/prefix_audit.py) checked the actual decoded keys and values against all 56 staged fingerprints before using each layer. It also checked the shorter prefixes against their corresponding packed builds.
- **New continuations** · At each layer the verifier ran the original MLX-LM block with both heads together, a regular KV cache and the original causal mask. It used each proposed token only as input for the next step. Three fixed prompts of 13, 12 and 9 input tokens each produced four predictions per length. The [report](../runs/research/prefix-audit-1048576.json) binds the reference, native parent, three builds and three sets of predictions.
- **Cost** · One shared verification pass read 22.56 GB of packed KV after opening the archive. The [verifier](../runs/research/prefix-audit-1048576.time) peaked at **1.93 GB** and reported **115.02 s** including setup. Building the two histories was separate. Verification costs here are separate from live query latency.
- **Interpretation** · At 1M two different prompts produced the same four IDs. Matching scores show that the two executions agree. They do not establish that extrapolated Qwen can answer arbitrary questions about the input.

### What does a query cost at 1M?

| After 1,048,576 inputs | [Two heads together](../runs/research/wide-1048576.json) | [Split heads](../runs/research/probe-1048576-after.json) |
|---|---:|---:|
| First prediction, median of three prompts | 26.92 s | **26.39 s** |
| Four predictions, median | 83.97 s | **58.15 s** |
| Rate after the first prediction, median | 0.052 tokens/s | **0.093 tokens/s** |
| Packed KV reads per prompt, four scans | 90.25 GB | 90.25 GB |
| Peak process memory | [1.86 GB](../runs/research/wide-1048576.time) | [2.00 GB](../runs/research/probe-1048576-after.time) |

- **Same archive** · The two paths matched all 12 greedy choices and the digests of 1,823,232 logits and 66,048 normalized hidden values. The split path also used four uncached read workers. We changed both the file access method and attention layout.
- **What the timer covers** · Each question starts after all 1,048,576 historical positions. It includes weight loading by layer, disk reads, decoding KV, attention and scoring. Opening and validating the archive took 30.29 s with both heads together and 30.14 s with split heads, once per process. The three timers also exclude a separate replay of the final 512 inputs.
- **What stays small** · The first million IDs fit in 951,159 bytes when encoded separately. The complete source tape has four million IDs. The 22.56 GB KV files let the model use every position without repeating the historical prefill. They stay on disk between requests. Peak process memory excludes other jobs and the OS file cache.
- **Limits** · This was a shared machine. Each point is a different prompt with 9–13 input tokens. These timings miss both targets of two seconds to start and one token per second afterward.

### Run the checks

Use the [long build](scaling.md#extending-to-786432) with its 4M input tape and matching build and probe reports. The preflight works before the 1M segment is ready. The digest below identifies the published reference. If generating a fresh reference, use its independently recorded digest and matching stock parent.

```bash
common=(--directory results/long --extrapolate
  --native runs/overnight/native-reference.json --control runs/overnight/million-build.json
  --control-sha256 e2b9477574da862f825549bbaa9d0edadbeef2e8aa7e0a99d0981786124b6b84
  --pair runs/research/seg-524288.json runs/research/probe-524288-after.json
  --pair runs/research/seg-786432.json runs/research/probe-786432-after.json)
python experiments/prefix_audit.py "${common[@]}" --preflight --out results/million-input.json

# Extend the same checkpoint, then verify before appending further segments
python experiments/segmented_dense.py --directory results/long --resume \
  --native runs/overnight/native-reference.json --tokens 4194304 --through 1048576 \
  --extrapolate --checkpoint-layers 1 --reserve-gb 24 --out results/seg-1048576.json
python experiments/packed_probe.py --directory results/long --extrapolate --after \
  --uncached --build results/seg-1048576.json --out results/probe-1048576-after.json
python experiments/packed_probe.py --directory results/long --extrapolate --after --wide \
  --build results/seg-1048576.json --reference results/probe-1048576-after.json \
  --out results/wide-1048576.json
python experiments/prefix_audit.py "${common[@]}" \
  --pair results/seg-1048576.json results/probe-1048576-after.json \
  --out results/prefix-audit-1048576.json
```
