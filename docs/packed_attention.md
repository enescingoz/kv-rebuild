# Exact disk-backed attention on Apple Silicon

**131,072 tokens, Qwen2.5-1.5B BF16, M5 MacBook Air.** Reading keys and values straight into MLX buffers cut the measured time for 15 separate queries from **28.36 s to 17.86 s**. The stored tensors in this timing test are uncompressed. A separate file experiment reduced the cache from **3.76 GB to 2.82 GB**.

[All benchmarks](benchmarks.md) · [Stock reference](dense_archive.md) · [Run the tests](#reproduce)

## Does skipping a copy help?

| Same 15 prompts | Original copying reader | Direct reads | Time ratio | Peak process, original → direct |
|---|---:|---:|---:|---:|
| One at a time, resident weights | [28.36 s](../runs/research/copy-single.json) | [17.86 s](../runs/research/direct-single.json) | 1.59× | [3.62 GB](../runs/research/copy-single.time) → [3.50 GB](../runs/research/direct-single.time) |
| Shared batch, resident weights | [19.26 s](../runs/research/copy-resident.json) | [10.24 s](../runs/research/direct-batch.json) | 1.88× | [3.57 GB](../runs/research/copy-resident.time) → [3.45 GB](../runs/research/direct-batch.time) |
| Shared batch, staged weights | [16.75 s](../runs/research/copy-staged.json) | [10.87 s](../runs/research/direct-staged.json) | 1.54× | [0.97 GB](../runs/research/copy-staged.time) → [0.89 GB](../runs/research/direct-staged.time) |

- **Exactness.** All six runs matched the [independent MLX-LM reference](../runs/overnight/native-reference.json) on 60/60 greedy tokens and the fingerprints of 9,116,160 BF16 logits and all sampled hidden outputs. Each row repeats the same 60 predictions.
- **Timing.** Three prompts at each of five positions. Four predictions per prompt. Totals exclude opening and validation, which took another 1.32–1.43 s. Each configuration ran once on a shared machine. Disk caching, temperature and other activity can change timings.
- **Memory.** Decimal GB from macOS peak process footprint, including initialization. The operating system can cache files outside that process. The batch read 14.97 GB of logical KV across four steps. Separate queries requested 115.39 GB.
- **Tradeoff.** Sharing reads improves throughput. Waiting for the first predictions took **5.85 s** in the direct batch with resident weights. For interactive use we measure a single request separately.

### How long did a single request take?

| Prefix | Copy, first prediction | Direct, first prediction | Copy, four predictions | Direct, four predictions |
|---:|---:|---:|---:|---:|
| 8,192 | 0.105 s | 0.100 s | 0.341 s | 0.320 s |
| 32,768 | 0.344 s | 0.264 s | 0.981 s | 0.647 s |
| 65,536 | 0.634 s | 0.569 s | 1.779 s | 1.188 s |
| 98,304 | 0.958 s | 0.713 s | 2.648 s | 1.614 s |
| 130,560 | 1.178 s | **0.971 s** | 3.582 s | **2.026 s** |

Medians over three prompts at each prefix. The [stock reader](dense_archive.md#what-it-costs-to-branch) still finished four predictions in 0.799 s at 130,560 tokens. Our working target for interactive use at 4M is a median under two seconds to the first prediction and at least one token per second after that on warm, individual requests. We have no qualifying 4M measurement.

The [direct reader](../experiments/unified_head.py) allocates two writable MLX arrays, one for keys and one for values. It loads one KV head into those arrays, appends a private suffix and evaluates attention for the corresponding six query heads. It synchronizes before any overwrite. Branches run in descending prefix order so earlier overwrites cannot leak into later requests.

## What did lossless compression save?

| [Storage experiment](../runs/research/packed-control.json) | Raw dense KV | Packed dense KV |
|---|---:|---:|
| Input positions | 131,072 | 131,072 |
| Bytes on disk including the packed manifest | 3,758,096,384 for K and V | 2,820,365,612 |
| K and V matched after reopening | Reference | 🟢 28/28 layers |
| File conversion and round-trip checks | — | 14.72 s |
| Decode and hash after opening | — | 3.83 s |

The packed files saved **24.95%** on this input. Conversion [peaked at 94 MB](../runs/research/packed-control.time), excluding the original model run. The comparison uses an existing raw KV archive as input. It excludes model weights, input IDs and checkpoints. Raw counts exclude the original manifest.

- A BF16 value has a sign bit, eight exponent bits and seven fraction bits. The [codec](../experiments/bf16_codec.c) preserves the sign and fraction in a byte. Each page selects the 16 consecutive exponents covering the most values. It stores their offsets in four bits each.
- Outliers carry their original exponents and positions. If this costs too much, the page stores the original bytes. This preserves unusual values, signed zeros and NaN payloads. No conversion to floating point occurs.
- A page covers up to 16,384 positions of one head. The [writer](../experiments/packed_archive.py) compares decoded bytes with the source before accepting a file. Reopening validates file hashes. The raw tensor fingerprints must also match the stock reference.
- Applying this ratio to a 4M dense cache would imply about **90 GB on disk**. This is an estimate. The **5.57 MB** local-attention experiment stores a token archive and a small active cache. The packed dense method still retains every historical key and value.

## What does decoding cost?

Same 15 prompts in a batch, staged weights and four predictions per prompt. Both packed readers reproduced all 60 predictions, hidden fingerprints and vocabulary score fingerprints from stock Qwen.

| Reader | File bytes requested | First round | Total | Peak process |
|---|---:|---:|---:|---:|
| [Raw BF16](../runs/research/direct-staged.json) | 14.97 GB | 6.01 s | 10.87 s | [0.89 GB](../runs/research/direct-staged.time) |
| [Packed](../runs/research/packed-staged.json) | 11.28 GB | 6.41 s | 12.74 s | [0.90 GB](../runs/research/packed-staged.time) |
| [Packed, decode K and V concurrently](../runs/research/packed-parallel.json) | 11.28 GB | 5.79 s | 12.13 s | [0.91 GB](../runs/research/packed-parallel.time) |

Packing saved storage and reduced the bytes requested from files. Decoding added enough work to make both packed trials slower than reading raw BF16 on this machine. Requests include the last partial page, and the OS may serve them from its file cache. Single runs cannot establish how much parallel decoding helps.

## Reproduce

Use the [pinned environment](method.md#reproduce), a C11 compiler for the codec and the [stock reference](dense_archive.md#reproduce). Keep the raw cache and packed files private. The scripts compile the local C source in a temporary directory. No third-party codec is required.

```bash
ref=results/native-reference.json
cache=results/dense-cache
python experiments/packed_archive.py --reference "$ref" --input "$cache" \
  --directory results/packed --out results/packed-control.json

run_reader() {
  name=$1
  shift
  /usr/bin/time -l -o "results/$name.time" python experiments/dense_batch.py \
    --reference "$ref" --directory "$cache" --split-heads --out "results/$name.json" "$@"
}
run_reader direct-batch --direct --resident
run_reader direct-single --direct --resident --serial
run_reader direct-staged --direct
run_reader copy-resident --resident
run_reader copy-staged
run_reader copy-single --resident --serial
cache=results/packed
run_reader packed-staged --direct --packed
run_reader packed-parallel --direct --packed --parallel
```

Check the saved comparisons with `python3 experiments/test_research_results.py`. Run the codec tests with `python experiments/test_packed_kv.py`.
