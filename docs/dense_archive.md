# Exact dense attention with a disk-backed cache

**Qwen2.5-1.5B BF16 · 131,072 input tokens · 15 prompts.** The stock and disk-backed runs produced the same 60 greedy predictions. We checked the scores for every vocabulary entry, including tokens the model did not choose.

[All benchmarks](benchmarks.md) · [Stock comparison](benchmarks.md#stock-qwen-vs-kv-rebuild) · [Reproduce](#reproduce)

## How much RAM does each implementation use?

| Process peak on the M5 MacBook Air | Stock MLX-LM | KV on disk, weights resident | KV and weights loaded as needed |
|---|---:|---:|---:|
| Reference or build | 🔴 [7.63 GB](../runs/overnight/native-reference.time) | [4.26 GB](../runs/overnight/native-build.time) | 🟢 [1.27 GB](../runs/overnight/staged-native.time) |
| Individual queries in a fresh process | — | [4.24 GB](../runs/overnight/native-fork.time) | [1.04 GB](../runs/overnight/native-single.time) |
| Shared batch of 15 queries | — | — | 🟢 [0.95 GB](../runs/overnight/native-heads.time) |
| KV files retained | 0 GB | 3.76 GB | 3.76 GB |
| Layers with matching K and V | Reference | [28/28](../runs/overnight/native-build.json) | [28/28](../runs/overnight/staged-native.json) |
| Matching branch predictions | Reference | [60/60](../runs/overnight/native-fork.json) | [60/60](../runs/overnight/native-heads.json) |
| Matching BF16 logit values by digest | Reference | 9,116,160/9,116,160 | 9,116,160/9,116,160 |

- **Stock** ran prefill and all prompts in one process. Dashes indicate a phase without its own measurement. Each other peak comes from a separate process. The peaks do not add together.
- **Both builds** produced the same KV fingerprints as stock. The split-head batch reused files from the resident-weight build. The 1.27 GB staged build had its own [three-prompt reopening test](../runs/overnight/staged-native-fork.json). These rows describe separate experiments.
- **Storage** counts dense KV alone. Model weights, the optional 0.40 GB restart checkpoint and system file cache are separate. Memory figures are decimal GB from macOS `/usr/bin/time -l` peak footprint. See [how layer and head loading work](staged_attention.md#one-kv-head-at-a-time).

## What it costs to branch

[Follow-up with direct reads](packed_attention.md) · At 130,560 tokens, keeping the model resident and reading directly into MLX cut the median for four predictions to **2.03 s**. The table below records the earlier implementations.

Each row is the median of three individual prompts. All three readers start with the model or archive ready. Timings cover four predictions per prompt. Both disk readers fetch the whole prefix for each prediction. The OS can serve some of those reads from cached pages.

| Prefix tokens | [Stock](../runs/overnight/native-reference.json) | [Weights resident](../runs/overnight/native-fork.json) | [One KV head at a time](../runs/overnight/native-single.json) | KV read per disk branch |
|---:|---:|---:|---:|---:|
| 8,192 | 0.204 s | 0.388 s | 1.106 s | 0.94 GB |
| 32,768 | 0.329 s | 1.226 s | 1.593 s | 3.76 GB |
| 65,536 | 0.451 s | 2.415 s | 2.702 s | 7.52 GB |
| 98,304 | 0.632 s | 3.396 s | 3.545 s | 11.27 GB |
| 130,560 | **0.799 s** | 4.964 s | **4.178 s** | 14.97 GB |

The split reader took **39.31 s** to serve all 15 prompts individually and **15.96 s** to serve them together. Sharing reads improved throughput, though the batch took 7.32 s to produce its first predictions. Opening and validating the cache separately took 1.41 s for the individual run and 1.39 s for the batch.

## How we checked it

1. Tokenize the first 131,072 tokens of the same Python source used for the 4M local run. This is the [configured maximum](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/main/config.json) for the base checkpoint. Branches leave room for the new question and generation.
2. Run [stock MLX-LM](../experiments/dense_reference.py) on blocks of 512. At each of five prefixes, append three different prompts separately, then trim the temporary continuation from every cache. Record SHA-256 hashes of the BF16 tensors and the actual greedy IDs.
3. Run [the alternative order](../experiments/dense_archive.py) on the same input. Process an entire layer across all blocks before the next layer. Every block still sees its lower layer and all prior keys and values at its own layer. Keep all intermediate token vectors for one layer, and save the finished layer's full KV to disk.
4. Compare every layer's K and V, all 201,326,592 normalized hidden outputs and a vocabulary vector at the end of every block (38,895,616 logits) by digest. Reopen the archive and compare hidden outputs, greedy IDs and 9,116,160 logits across the 15 branches. The reference file is for grading. Only the model weights, cache and new prompt enter inference. Each of 15 prompts produces 4 score vectors of 151,936 values each. The 9,116,160 values count those 60 vectors separately from the prefill checks.

[Cache offloading](https://huggingface.co/docs/transformers/en/kv_cache#cache-offloading) is an established memory tradeoff. This control retains the full dense KV. Its storage and read volume grow linearly with length. At 4,194,304 tokens each full read would be **120.26 GB**. Dense prefill also still performs quadratic attention work. The 4M local replay experiment uses a different attention pattern.

## Does exact local replay reproduce full attention?

**No.** We ran the [local stream](../experiments/attention_gap.py) on the stock reference’s identical 131,072 token IDs, checkpoint and runtime. Rewinding from the tape restored the local cursor at all five branch points. Predictions still differed from stock.

| [Matched comparison](../runs/overnight/attention-gap.json) | Local attention | Stock full attention |
|---|---:|---:|
| Correct next ID at every 512th position with a known next token | 166/255 (65.1%) | 198/255 (77.6%) |
| Same top prediction as stock at block ends | 201/256 (78.5%) | 256/256 |
| Same top prediction after new prompts | 38/60 (63.3%) | 60/60 |
| Same complete BF16 logit vector, both tests combined | 0/316 | 316/316 |

Each prompt starts from one of five matching **input** prefixes. For the last three predictions per prompt, both paths receive the preceding stock token, even when the local model chose something else. That prevents errors from compounding through different inputs. The 256th source position has no next-token label. These are sparse samples from one Python stream. They measure agreement between two inference procedures, without scoring the quality of natural-language answers.

## Can one value vector represent each token ID?

The first layer's input embedding depends only on the token ID. We checked the dense **value** vectors of all 123,388 repeated tokens against the first occurrence of each ID. [All 123,388 matched in layer 1. Zero matched in each of layers 2–28.](../runs/overnight/shared-values.json) Later layers see contextualized hidden states. This rules out that simple dictionary on this input. It says nothing about other exact compression methods.

## Reproduce

Use the [pinned environment and base model](method.md#reproduce). Choose a fresh cache directory with at least 6 GB free. The raw KV files, like the original prompt, should stay private.

```bash
mkdir -p results
ref=results/native-reference.json
cache=results/dense-cache
/usr/bin/time -l -o results/native-reference.time python experiments/dense_reference.py --out "$ref"
python experiments/attention_gap.py --native "$ref" --out results/attention-gap.json
/usr/bin/time -l -o results/native-build.time python experiments/dense_archive.py build --reference "$ref" \
  --directory "$cache" --out results/native-build.json
/usr/bin/time -l -o results/native-fork.time python experiments/dense_archive.py fork --reference "$ref" \
  --directory "$cache" --out results/native-fork.json
python experiments/value_sharing.py --reference "$ref" --directory "$cache" \
  --out results/shared-values.json
```

For the 1.27 GB build and 0.95 GB query run, continue with the [staging and split-head commands](staged_attention.md#reproduce).

## Branch on your own file

Use a trusted UTF-8 file with at most 131,072 tokens. The dense session keeps the full 28,672 bytes per position on disk. Precomputing is optional. Without a dense cache, the same [resume command](semantic_rewind.md#try-a-branch) uses local attention.

```bash
mkdir -p results
python experiments/reopen.py pack README.md results/readme.qbc
python experiments/reopen.py precompute results/readme.qbc --dense-cache results/readme-kv
python experiments/reopen.py resume results/readme.qbc --dense-cache results/readme-kv \
  --end 512 --suffix ' What was the memory budget?' --steps 4
```

- Replace `--end 512` with any valid token count, an exact `--quote` or an [indexed assignment question](semantic_rewind.md#try-a-branch). The locator selects a position. Use `--suffix` for text you want Qwen to see after that position. The model is a base checkpoint, so a continuation may be a poor answer.
- At a 512-token boundary with new text, the [dense branch](../experiments/dense_session.py) reuses every earlier KV entry. Within a block, it recomputes the partial block in the same shape as a fresh stock prefill ending there. Without new text it also needs the final hidden vector. At most 512 original positions run again.
- The output includes the number of original positions replayed, dense KV file size, logical query reads and timing. Opening validates the tape, model and cache files. This reads the cache once before the additional per-prediction reads. **Keep the tape and dense KV private.**
- A [model-backed regression test](../experiments/test_dense_session.py) compares both modes with stock at offsets 1, 178, 512, 519, 1,024 and 1,167 on a deterministic test input. Run it with `CHECK_MODEL=1 python -m unittest discover -s experiments -p test_dense_session.py`.
