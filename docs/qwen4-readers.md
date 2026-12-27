# Qwen4 reader comparison

At **131,072 tokens**, the parallel reader used **3.14 GB** of peak process memory. The oMLX control used **11.35 GB**. Both produced the same 25 greedy predictions, hidden states and logits on five station questions.

## Memory at 512K

**Where does 34.02 GB come from?** This estimate keeps all the text weights and native cache in RAM for the same Qwen4-35B-A3B oQ4e checkpoint used in chat. Both configurations leave the 12.80 GB n-gram lookup table on disk. Neither uses vision.

| What would be resident at 524,288 positions | GB |
|---|---:|
| Quantized text weights, including every expert | 21.01 |
| Multi-token prediction (MTP) weights | 0.51 |
| BF16 keys and values in 10 sparse attention layers | 10.74 |
| Raw and pooled index keys, positions and 30 recurrent layers | 1.76 |
| **Estimated tensor footprint** | **34.02** |

- **Estimate** · The [calculator](../experiments/qwen4_lowram/resident_budget.py) checks all seven model shards, sums their text tensors and counts the [native cache](../experiments/qwen4_lowram/reference.py) at the prefix boundary. It excludes scratch buffers and runtime overhead. [Exact byte counts](../runs/qwen4/524288/cache/budget.json)
- **Measured chat** · **7.14 GB peak process memory** with 32 expert slots per layer, shared KV reads and MTP. This includes runtime overhead and excludes the OS file cache. The [12.48 GB saved prefix](../runs/qwen4/524288/chat/audit.json) includes token IDs and one recurrent snapshot. It omits position arrays that the reader regenerates. Model files and earlier recovery checkpoints take additional disk space.
- **Recalculate** · After the [512K build](qwen4.md#repeat-on-apple-silicon), run `python -m qwen4_lowram.resident_budget --model "$M" --root "$R"`. A runtime that also pages experts can use less than 34.02 GB.

## Isolating the KV cache

We changed where the cache lived and kept the same expert reader, four workers and seven short questions. Both runs used the stock index scorer, no resident expert slots and no MTP.

| 524,288 tokens | Peak process RAM | First token | Predictions per pass |
|---|---:|---:|---:|
| [All KV in RAM](../runs/qwen4/524288/cache/full.json) | 16.79 GB | 2.59 s | 22/22 |
| [Selected KV from disk](../runs/qwen4/524288/cache/rebuild.json) | 3.56 GB | 0.86 s | 22/22 |

- **79% lower process peak** on these questions. Greedy IDs, hidden states and logits matched the [same reference](../runs/qwen4/524288/reference.json) in both passes.
- Each row used a fresh process in table order. Times are second-pass medians. The OS served the second disk-backed pass from cache. The answers were 1–5 tokens long. See [longer chat replies](qwen4-chat.md#three-chats-at-512k) for sustained generation.
- To repeat, use `compare 524288 full 4` followed by `compare 524288 rebuild 4` from the [reproduction steps](#reproduce).

## Short answers on the same Mac

| Prefix | Reader and results | Peak RAM | MLX peak | First token | Decode | GPU busy |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 65,536 | [oMLX](../runs/qwen4/65536/omlx.json) | 9.64 GB | 9.39 GB | 0.56 s | 7.11 tok/s | 76% |
| 65,536 | [KV Rebuild](../runs/qwen4/65536/rebuild.json) | 3.09 GB | 2.85 GB | 0.88 s | 3.42 tok/s | 65% |
| 131,072 | [oMLX](../runs/qwen4/131072/omlx.json) | 11.35 GB | 11.12 GB | 0.61 s | 5.96 tok/s | 75% |
| 131,072 | [KV Rebuild](../runs/qwen4/131072/rebuild.json) | 3.14 GB | 2.90 GB | 0.69 s | 4.94 tok/s | 54% |
| 262,144 | [oMLX](../runs/qwen4/262144/omlx.json) | 14.77 GB | 14.59 GB | 1.09 s | 3.38 tok/s | 64% |
| 262,144 | [KV Rebuild](../runs/qwen4/262144/rebuild.json) | 3.28 GB | 3.04 GB | 0.79 s | 4.41 tok/s | 55% |
| 524,288 | [KV Rebuild](../runs/qwen4/524288/rebuild.json) | 3.55 GB | 3.33 GB | 0.95 s | 3.27 tok/s | 68% |

- **Memory** fell by 68–78% across the three paired tests. Speed varied. At 131K, both readers finished at about 2.8 visible tokens/s including question processing and the stop.
- **Parity** held for 19, 25 and 28 predictions per pass at 65K, 131K and 262K. These are repeated short, synthetic questions. At 524K we omitted the oMLX control. KV Rebuild matched all 22 steps of the [independent continuation check](../runs/qwen4/524288/reference.json).
- **oMLX control** uses the installed 0.8.5 expert offloader with 64 of 256 slots per layer and all historical KV in memory. This tests the text engine directly, with the server, vision and speculative decoding excluded.
- **KV Rebuild** reads selected historical blocks and routed expert rows into reusable buffers. Both readers use the same quantized [checkpoint](../runs/qwen4/checkpoint.json), native sparse attention, disk-backed n-gram table and greedy decoding.

## An 80-token answer at 131K

To isolate what changing the KV layout does, we kept the same parallel expert reader in both runs. Both matched the [model control](../runs/qwen4/131072/long/reference.json) on **80/80 predictions**, **19,865,600 logits** and **655,360 hidden values**.

| Historical KV | Peak RAM | MLX peak | First token | Decode | Disk reads during the pass |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [All resident](../runs/qwen4/131072/long/full.json) | 6.67 GB | 6.52 GB | 2.56 s | 3.21 tok/s | 5.87 GB |
| [Selected from disk](../runs/qwen4/131072/long/rebuild.json) | 3.41 GB | 3.19 GB | 1.73 s | 4.77 tok/s | 0.00 GB |

- The OS served the second selected pass from cache. The first read 6.18 GB and decoded at 4.01 tok/s. A [separate run](../runs/qwen4/131072/long/query.json) reached 3.01 tok/s. These measurements depend on file cache and disk activity.
- The model started its training note with an irrelevant “Must call tool” line. Matching its output does not establish answer quality. Generation stopped at the 80-token limit.
- The [oMLX expert control](../runs/qwen4/131072/long/omlx.json) produced different wording on the longer prompt. We exclude it from the identical-output comparison. The [shorter prompts with all KV resident](../runs/qwen4/131072/full.json) also matched the reference when using KV Rebuild’s expert reader.

## Single-token index check

- Qwen4 scores all complete four-token blocks before it selects 512. The optional `--index fused` path reads BF16 keys directly and computes four FP32 dot products per block. The order of the additions matters near the cutoff. It is limited to MLX 0.32.5 on M5.
- `--index audit` runs both implementations for each generated input, checks every selected block and compares newly pooled keys. The [65K audit](../runs/qwen4/65536/index-check.json) matched **19/19** predictions, hidden states and logits. It ran alongside two prefix jobs. Use it for correctness only.
- The tables above use the original indexer. Standard multi-token questions still use the original path in all modes.

### Two causal positions in one index scan

- During [paired chat](qwen4-chat.md), both positions reuse each pooled key. The first position cannot select a block completed by the second. Qwen4 still fetches each position’s own KV blocks.
- The [Metal test](../experiments/qwen4_lowram/test_metal.py) checks one or two positions at every four-token boundary offset, with both random and tied scores. All **89,670,184 dot products** and **22,417,546 reduced scores** matched independent single-position calls bit for bit. All 208 cases selected identical blocks.
- Repeat with `PYTHONPATH=experiments python -m unittest qwen4_lowram.test_metal` on M5 with MLX 0.32.5. These checks isolate index selection. They do not measure chat speed.

## How to read the numbers

- Run each engine in a fresh process. Load the same prefix once. Ask the same questions twice, resetting the suffix for every request. Both passes are saved. The tables show the second.
- First-token time includes the question after setup. Decode covers visible tokens after the first and excludes stops. One-token answers have no decode rate. The short-answer columns are medians.
- Peak RAM is the lifetime process footprint in decimal GB, including setup and MLX. MLX peak measures active MLX allocations in the same unified memory. These two peaks can occur at different times. Do not add them. System file cache is separate. GPU busy is average **device-wide** utilization sampled about every 250 ms, including any other work.
- The 131K resident **estimate** is 24.18 GB if all 18.12 GB of experts, 2.89 GB of shared text weights and 3.17 GB of history stay in RAM. It excludes the 12.80 GB n-gram table, model components unused by text generation and allocator overhead. The oMLX measurements use partial expert residency.

## Reproduce

First [build the prefixes](qwen4.md#repeat-on-apple-silicon). Use the same runtime plus oMLX 0.8.5 for the oMLX control. Use your own saved query paths for rebuilt checkpoints. The comparison checks the checkpoint hash.

```bash
export PYTHONPATH=experiments
python -m unittest qwen4_lowram.test_timing tests.test_qwen4_lowram
D=runs/qwen4/524288
python -m qwen4_lowram.timing "$D/query.json" "$D/cache/full.json" "$D/cache/rebuild.json"
D=runs/qwen4/131072
python -m qwen4_lowram.timing "$D/query.json" "$D/omlx.json" "$D/rebuild.json"
python -m qwen4_lowram.timing "$D/long/query.json" "$D/long/full.json" "$D/long/rebuild.json"
python -m qwen4_lowram.timing --show-differences "$D/long/query.json" "$D/long/omlx.json"

# Same M and R as the prefix build. Each call starts a fresh process.
compare() {
  python -m qwen4_lowram.compare --model "$M" --root "$R" --rounds 2 \
    --prompts "$R/query-$1.json" --engine "$2" --workers "$3" \
    --output "$R/$2-$1.json"
}
compare 131072 omlx 0
compare 131072 rebuild 4
compare 131072 full 4

python -m qwen4_lowram.compare --model "$M" --root "$R" --rounds 1 \
  --prompts "$R/query-65536.json" --engine rebuild --workers 4 --index audit \
  --output "$R/index-check.json"
python -m qwen4_lowram.timing "$R/query-65536.json" "$R/index-check.json"

python -m qwen4_lowram.query --model "$M" --root "$R" --at 131072 --workers 4 \
  --question "Write a 120-word training note for a new dispatcher. Explain how to read the timestamps, city pairs, platform numbers, and status notes in this log. Write in full sentences. Use plain English." \
  --limit 80 --output "$R/query-long.json"
compare long full 4
compare long rebuild 4
compare long omlx 0
python -m qwen4_lowram.reference --model "$M" --root "$R" --verify "$R/query-long.json" \
  --output "$R/ref-long.json"
python -m qwen4_lowram.audit --root "$R" --query "$R/query-long.json" --reference "$R/ref-long.json"
```
