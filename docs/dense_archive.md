# Exact dense attention with a disk-backed cache

**Qwen2.5-1.5B BF16, 131,072 tokens, 15 new prompts.** Every sampled prediction matched the stock model. Keeping the full KV files on disk reduced the memory the process needed. Each answer still reads the entire prefix once per generated token.

| Measured on an M5 MacBook Air | Stock MLX-LM | Layer-at-a-time build | Reopened in a new process |
|---|---:|---:|---:|
| Peak process footprint | [7.63 GB](../runs/overnight/native-reference.time) | [4.26 GB](../runs/overnight/native-build.time) | [4.24 GB](../runs/overnight/native-fork.time) |
| Dense KV stored on disk | 0 | 3.76 GB | same files |
| Prompt processing | [stock reference](../runs/overnight/native-reference.json) | [338.37 s](../runs/overnight/native-build.json) | none |
| Verification | standard KVCache | 28/28 layers, 256/256 blocks | [60/60 predictions](../runs/overnight/native-fork.json) |

The reference also ran the 15 branches. The build timer excludes model loading and tokenization. The second process checked the archive's hashes in 2.02 s before timed queries. File reads may be served by the macOS page cache. The process footprint excludes other programs and any separate operating system file cache. All GB are decimal.

## What it costs to branch

Each row is the median for three new prompts from the same prefix. Timers start with the model loaded and stop after four greedy predictions. The last column counts bytes requested from files, including repeated reads. It does not measure physical SSD traffic.

| Prefix tokens | Stock, four predictions | Reopened, first | Reopened, four | Read per branch |
|---:|---:|---:|---:|---:|
| 8,192 | 0.204 s | 0.162 s | 0.388 s | 0.94 GB |
| 32,768 | 0.329 s | 0.375 s | 1.226 s | 3.76 GB |
| 65,536 | 0.451 s | 0.747 s | 2.415 s | 7.52 GB |
| 98,304 | 0.632 s | 1.095 s | 3.396 s | 11.27 GB |
| 130,560 | 0.799 s | 1.555 s | 4.964 s | 14.97 GB |

## How we checked it

1. Tokenize the first 131,072 tokens of the same Python source used for the 4M local run. This is the [configured maximum](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/main/config.json) for the base checkpoint. Branches leave room for the new question and generation.
2. Run [stock MLX-LM](../experiments/dense_reference.py) on blocks of 512. At each of five prefixes, append three different prompts separately, then trim the temporary continuation from every cache. Record SHA-256 hashes of the BF16 tensors and the actual greedy IDs.
3. Run [the alternative order](../experiments/dense_archive.py) on the same input. Process an entire layer across all blocks before the next layer. Every block still sees its lower layer and all prior keys and values at its own layer. Keep all intermediate token vectors for one layer, and save the finished layer's full KV to disk.
4. Compare every layer's K and V, all 201,326,592 normalized hidden outputs and a vocabulary vector at the end of every block (38,895,616 logits) by digest. Reopen the archive and compare hidden outputs, greedy IDs and 9,116,160 logits across the 15 branches. The reference file is for grading. The NN inputs are the model weights, cache and new prompt only.

[Cache offloading](https://huggingface.co/docs/transformers/en/kv_cache#cache-offloading) is an established memory tradeoff. This control retains the full dense KV. Its storage and read volume grow linearly with length. At 4,194,304 tokens each full read would be **120.26 GB**. Dense prefill also still performs quadratic attention work. The 4M local replay experiment uses a different attention pattern.

## Can one value vector represent each token ID?

The first layer's input embedding depends only on the token ID. We checked the dense **value** vectors of all 123,388 repeated tokens against the first occurrence of each ID. [All 123,388 matched in layer 1. Zero matched in each of layers 2–28.](../runs/overnight/shared-values.json) Later layers see contextualized hidden states. This rules out that simple dictionary on this input. It says nothing about other exact compression methods.

## Reproduce

Use the [pinned environment and base model](method.md#reproduce). Choose a fresh cache directory with at least 6 GB free. The raw KV files, like the original prompt, should stay private.

```bash
mkdir -p results
ref=results/native-reference.json
cache=results/dense-cache
/usr/bin/time -l python experiments/dense_reference.py --out "$ref"
/usr/bin/time -l python experiments/dense_archive.py build --reference "$ref" \
  --directory "$cache" --out results/native-build.json
/usr/bin/time -l python experiments/dense_archive.py fork --reference "$ref" \
  --directory "$cache" --out results/native-fork.json
python experiments/value_sharing.py --reference "$ref" --directory "$cache" \
  --out results/shared-values.json
```
