# Qwen4 on a small memory budget

**[Chat at 512K](qwen4-chat.md#three-chats-at-512k)** · Three conversations over the same saved railway log reached **10.04–11.38 tok/s** on long replies and **7.14 GB peak process memory**. All 771 predictions matched the full-cache control. [How we estimated 34.02 GB for resident weights and cache](qwen4-readers.md#memory-at-512k)

**Short questions** · The table below uses an earlier reader. At 524,288 positions it answered seven station questions at **4.26 GB peak**. It ran the original model’s attention and expert routing on every step. All 22 predictions matched a control that loaded every historical key and value for each layer.

This text-only experiment uses the [standard MLX oQ4e checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f). The checkpoint is already quantized. We apply no additional weight or KV quantization. All tests use greedy decoding with thinking off. The short questions use ordinary decoding. The chat experiment verifies proposals from Qwen4’s own multi-token prediction head.

[Chat with the checkpoint](qwen4-chat.md) · [Recall on ordinary records](qwen4-questions.md) · [Reader comparison](qwen4-readers.md)

## Results on an M5

| Prefix | Build peak | Query peak | History on disk | Stations | Matched predictions | First token | Decode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [65,536](../runs/qwen4/65536) | 2.24 GB | 3.61 GB | 1.62 GB | 4/4 | 19/19 | 1.33 s | 4.37 tok/s |
| [131,072](../runs/qwen4/131072) | 2.32 GB | 3.63 GB | 3.17 GB | 5/5 | 25/25 | 2.33 s | 2.36 tok/s |
| [262,144](../runs/qwen4/262144) | 2.99 GB | 3.84 GB | 6.27 GB | 6/6 | 28/28 | 1.45 s | 4.20 tok/s |
| [524,288](../runs/qwen4/524288) | 3.64 GB | 4.26 GB | 12.48 GB | 7/7 | 22/22 | 2.20 s | 2.42 tok/s |

- **Memory** uses the lifetime macOS process footprint in decimal GB, including MLX buffers. OS file cache is separate. Query peak RSS was 2.33, 3.64, 1.46 and 3.90 GB respectively. The two metrics overlap.
- **Storage** includes BF16 KV, raw and pooled index keys, one recurrent snapshot and one lossless token archive. Model files and earlier recovery checkpoints are separate. The snapshot grows with history.
- **Speed** is the median across the listed questions. Time to first token includes processing the question after setup. Decode counts subsequent visible tokens through the last visible token. Answers contained 1–5 visible tokens. Two one-token answers at 524K have no decode interval and count only toward first-token and end-to-end rates. Medians including the question and stop were 1.54, 0.97, 1.51 and 0.67 visible tok/s.
- **Quality** covers synthetic station names. For example, the record beginning at token 218 names Halley as the emerald train’s departure station. We strip Markdown emphasis when scoring. Each longer run repeats the earlier questions and adds one. The [harder questions](qwen4-questions.md) and [sustained chat test](qwen4-chat.md#three-chats-at-512k) measure different things.

## What matched?

- **65K from scratch** · The installed language model evaluated the same input in 2,048-token chunks with all experts and full caches, staging one layer at a time. All 65,536 input IDs, 112 cached tensors across 40 layers, and 536,870,912 final hidden values matched. One question also matched all five steps of this run. [Direct control](../runs/qwen4/65536/direct.json) · [Candidate prefix](../runs/qwen4/65536/prefix.json)
- **512K prefix** · The control recomputed 14 segments of 32,768 tokens after the checked 65K anchor. Each segment reused only its checked predecessor. The reference used standard caches, rebuilt pooled keys from raw keys and scored the entire index for each query row. Its first two segments used 2,048 rows at once, the next four used 512 and the last eight used 256. [Recomputation record](../runs/qwen4/chain.json)
- **Matches** · All 112 state tensors matched at every boundary. The final hidden rows matched at all 524,288 positions, covering 4,294,967,296 values including the direct anchor. The separate recomputation process peaked at 5.05 GB.
- **Continuations through 524K** · A separate reader loaded full-width KV and all experts, rebuilt pooled keys from the raw index and checked the next token at every emitted prefix, including stops. It matched all greedy IDs, final hidden rows and logits. The 524K check covers 5,463,040 logits and 180,224 hidden values. This test starts at the verified snapshot.
- **Failure caught** · Starting the first question at position zero after reopening kept the station name correct while changing the hidden states and logits. The reader now passes absolute positions explicitly.

## How it works

1. **Build once.** Process a suffix one layer at a time. Save the 30 recurrent layers' boundary states and the ten sparse layers' BF16 keys, values and index data. Keep the text as compressed token IDs.
2. **Select during inference.** Score the model's own pooled keys. Each sparse layer selects up to 512 four-token blocks per position, plus an unfinished tail. Read only selected historical blocks. Qwen4 uses native sparse attention. This is a different experiment from dense Qwen2.5.
3. **Preserve numerical order.** For multi-token questions, sort historical blocks and shift the suffix by a multiple of four. For a singleton, the tested M5 kernel accumulates visible tokens in 64 partial sums. The compact layout preserves each token's position modulo 64 and its rank within that partial. Naive packing changes the result.
4. **Page experts.** Keep the shared weights available and read the original rows chosen by the router. One decode step requested at most 41.46 MB of historical KV in these runs and 566.23 MB of expert weights. These are logical bytes. OS cache hits and SSD traffic vary.

## Parallel reader

[Compare memory, speed and GPU activity](qwen4-readers.md) · At 524K, the parallel reader reduced peak process memory to **3.55 GB** and matched all 22 steps.

Add `--workers 4` to the query command to read selected KV blocks and routed expert rows directly into reusable MLX buffers. This also reads only the input embeddings needed for the question and reuses the evaluated index prefix. The model files and the saved prefix stay unchanged.

- macOS and Command Line Tools for Xcode are required for this option. The reader compiles [the gather code](../experiments/qwen4_lowram/gather.c) in a private temporary directory.
- One request runs at a time. The reader waits for the next routing decision before reusing a buffer.
- The original Python reader remains available with `--workers 0`.

## Check the saved evidence

Run from the repository root with Python 3.11+ and NumPy. The offline tests compare saved reports and exercise corrupt inputs. They cannot replace recomputing a forward pass.

```bash
export PYTHONPATH=experiments
python -m unittest tests.test_qwen4_lowram qwen4_lowram.test_rounds qwen4_lowram.test_timing qwen4_lowram.test_probes
D=runs/qwen4/65536
python -m qwen4_lowram.audit --query "$D/query.json" --reference "$D/reference.json" \
  --direct "$D/direct.json" --prefix-evidence "$D/prefix.json"
python -m qwen4_lowram.certificate --certificate runs/qwen4/chain.json \
  --direct "$D/direct.json" --initial "$D/prefix.json" --query runs/qwen4/524288/query.json
```

## Repeat on Apple Silicon

Use a separate environment. The tested Python 3.11 runtime supplied MLX 0.32.5, NumPy 2.3.5, tiktoken 0.14.0, Transformers 5.25.1, [mlx-lm 0d4d3d0](https://github.com/ml-explore/mlx-lm/tree/0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d) and [mlx-vlm 36494b4](https://github.com/Neywa-Labs/mlx-vlm/tree/36494b42c7676081aa3c14878b3175b90c2fedf4). The latter must include `mlx_vlm.models.qwen4_exp`. Check the [model file hashes](../runs/qwen4/checkpoint.json). Compact decode is gated to the tested M5 layout. Other devices can try `--wide` with higher memory use.

```bash
export PYTHONPATH=experiments
M="$HOME/models/Qwen4-35B-A3B-oQ4e-mtp"
R=.local-artifacts/qwen4
mkdir -p "$R"
python -m unittest qwen4_lowram.test_metal qwen4_lowram.test_gather tests.test_qwen4_lowram

# The builder resumes at the last complete checkpoint. Keep 50 GB free.
build() {
  python -m qwen4_lowram.build --model "$M" --root "$R" --state-digests "$@"
}
build --through 4096
build --through 65536 --segment 30720
python -m qwen4_lowram.reference --model "$M" --root "$R" \
  --direct 65536 --output "$R/direct.json"
build --through 131072 --grouped

probe() {
  local n="$1"
  shift
  python -m qwen4_lowram.query --model "$M" --root "$R" --at "$n" \
    --output "$R/query-$n.json" --colors "$@" &&
  python -m qwen4_lowram.reference --model "$M" --root "$R" \
    --verify "$R/query-$n.json" --output "$R/ref-$n.json" &&
  python -m qwen4_lowram.audit --root "$R" --query "$R/query-$n.json" \
    --reference "$R/ref-$n.json"
}
probe 65536 emerald coral indigo ivory
python -m qwen4_lowram.audit --root "$R" --query "$R/query-65536.json" \
  --reference "$R/ref-65536.json" --direct "$R/direct.json" --prefix-evidence "$R/prefix.json"
probe 131072 emerald coral indigo ivory crimson
python -m qwen4_lowram.chain --model "$M" --root "$R" --direct "$R/direct.json" \
  --output "$R/chain.json" --through 131072
build --through 262144 --grouped
probe 262144 emerald coral indigo ivory crimson violet
python -m qwen4_lowram.chain --model "$M" --root "$R" --direct "$R/direct.json" \
  --output "$R/chain.json" --through 262144 --tile 512
build --through 524288 --grouped
probe 524288 emerald coral indigo ivory crimson violet silver
python -m qwen4_lowram.chain --model "$M" --root "$R" --direct "$R/direct.json" \
  --output "$R/chain.json" --through 524288 --tile 256
python -m qwen4_lowram.certificate --root "$R" --source "$R/chain.json" \
  --certificate "$R/certificate.json" --direct "$R/direct.json" \
  --initial "$R/prefix.json" --query "$R/query-524288.json"
```

Use only trusted local checkpoints. Fresh runs write their own timing metadata and checkpoint hashes. Use the output digests when comparing runs. The direct control intentionally holds more memory. Disk contention and OS caching affect timings.
