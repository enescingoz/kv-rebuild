# Original rare-span experiment

This page documents the first streaming baseline. The [current experiments](method.md) use a different attention schedule and separate exact reconstruction from selective recall.

Follow the [setup instructions](method.md#reproduce). Run commands from the project root. All model commands accept `--model PATH` for a local copy of the pinned BF16 checkpoint.

## One continuous stream

```bash
/usr/bin/time -l python experiments/experiment.py --tokens 4194304 --seed 20261223 > results/stream.jsonl
```

[Recorded answers and measurements](../runs/kv_only/stream.json) · Apple M5, 32 GB · Python 3.12.15 · MLX 0.32.5

| Tokens processed | Exact answers | Peak logical KV | Ingestion time |
|---:|---:|---:|---:|
| 65,536 | 1/1 | 6.89 MiB | 75 s |
| 262,144 | 1/1 | 6.89 MiB | 210 s |
| 524,288 | 2/2 | 6.89 MiB | 401 s |
| 1,048,576 | 2/2 | 6.89 MiB | 772 s |
| 2,097,152 | 3/3 | 6.89 MiB | 1,572 s |
| 4,194,304 | **5/5** | 6.89 MiB | 3,102 s |

Each row reuses the same stream and asks about codes already seen. **Five unique codes** appear once each, starting at offset 29,347. Earlier questions recur. Answers never feed back into the stream. The run averaged 1,352 tokens/s during ingestion and took 3,121 seconds overall, including loading, grading and a local KV export.

[The generator](../experiments/experiment.py) assembles short English sentences from a small vocabulary. The five labels and codes stand out against that repetition. We used a new seed for the 4M run after developing the selector on other seeds. This single run measures sparse recall. It says little about reasoning over long documents.

## What stays in memory

1. Qwen processes 128 new tokens through 28 layers at each step.
2. A table estimates token counts using three hashes. The selector scores 20-token windows by weighted log rarity. At most one window per step can replace the weakest of five retained spans. The selector sees no questions or answer key.
3. [The cache](../experiments/native.py) also keeps the first four positions and up to 20 recent ones. The next block attends to the retained keys and values at compacted rotary positions. Evicted positions are gone.
4. Each question starts from the same retained KV. Qwen generates six tokens greedily. A match requires the decoded string to equal the expected six digits exactly. No text lookup or replay is used to answer.

| Component | Bytes |
|---|---:|
| BF16 KV per position, 28 layers × 2 KV heads × 128 dimensions × K and V × 2 bytes | 28,672 |
| KV between blocks, up to 124 positions | 3,555,328 |
| Peak logical KV during ingestion, 124 retained + 128 new | 7,225,344 |
| Count table, scores, tail and two logical 64-bit counters | 98,420 |
| **Peak logical KV plus selector** | **7,323,764** |
| Budget of 7 MiB | 7,340,032 |

The total is 6.98 MiB, or 7.32 decimal MB. The 124 retained positions are included in the peak. We count one logical cache. Weights, temporary copies, rotated keys, activations, Python objects, evaluation data and query branches use additional RAM. Peak MLX allocations reached 3.22 GB. The process footprint peaked at 3.70 GB. These measurements overlap.

A full BF16 cache at 4,194,304 positions would require **112 GiB** by multiplication. This is a projection. The [model configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/8faed761d45a263340a0528343f099c05c9a4323/config.json) specifies 131,072 positions. This early test compared full attention at 8K. [Later experiments](extended_cache.md) checked longer inputs.

## Test recall after a restart

To include this check, add `--save` to the 4M command before starting. Choose an unused local filename.

```bash
python experiments/experiment.py --tokens 4194304 --seed 20261223 --save results/local.safetensors
python experiments/audit.py results/local.safetensors
```

The export holds only 28 key tensors and 28 value tensors. [The grader](../experiments/audit.py) sends prompts to two fresh [query processes](../experiments/query.py). One reads the intact KV. The other removes the five selected spans. The grader keeps the expected answers separate. Pass `--json` to see individual replies.

| Same five codes | Intact KV | Five spans removed |
|---|---:|---:|
| Question with answer prefix | 5/5 | 0/5 |
| Exact sentence prefix | 5/5 | 0/5 |
| Reworded question with the same label | 3/5 | 0/5 |
| Complete one argument in a partial JSON tool call | 4/5 | 0/5 |

[Recorded replies](../runs/kv_only/replay.json) cover the same five codes in four formats. The last test only measures filling in digits. No tool runs.

## Reproduce the controls

```bash
CHECK_MODEL=1 python -m unittest discover -s experiments -v
python experiments/controls.py --tokens 8192 --full
python experiments/controls.py --tokens 8192 --full --code
python experiments/controls.py --tokens 65536
```

[Control predictions](../runs/kv_only/controls.json) use seed 10719. The 8K backgrounds use identical labels, codes, offsets and prompts. The Python background comes from the first 8,192 tokens of the six files listed in [controls.py](../experiments/controls.py). Editing those files changes the input. Each command also runs a 16-code stress test against the five available spans.

Compare `input_sha256` across policies at the same length, background, seed and probe count. It hashes the input IDs as little-endian unsigned 32-bit integers. We added the 4M hashes after the original run by regenerating the input and checking every block and retention decision against the original implementation. The 4M answers and timings come from that original model run.

Related work includes [StreamingLLM](https://arxiv.org/abs/2309.17453) on attention sinks and [Scissorhands](https://arxiv.org/abs/2305.17118) on KV eviction.
