# KV Rebuild · Lossless token storage and local KV cache reconstruction

Three tests measure what Qwen2.5-1.5B can recover after KV cache eviction.

1. Compare every decoded token ID with an independently regenerated input.
2. At selected positions, compare every BF16 key, value and final hidden state against a reference run.
3. Ask Qwen a question and check the generated answer.

Passing one test does not imply passing the next.

## A bounded way to rebuild KV

We run unmodified Qwen2.5-1.5B weights with a **modified attention pattern**. A step processes 64 fresh tokens. They see the first four tokens, the previous block’s last 24 positions and their own causal prefix. Rotary positions are assigned in that compact order. The query-independent stream never reads the bank of selected pages.

### Why a seek works

Number the blocks from zero. Let `H(l,b)` be the hidden states of block `b` after layer `l`, starting with embeddings at layer zero. Treat the opening four positions as fixed.

- `H(0,b)` depends only on the IDs of block `b`.
- Attention at layer `l` can read `H(l−1,b)`, the tail of `H(l−1,b−1)` and the fixed opening positions. All other operations are positionwise.
- By induction, `H(l,b)` needs no other blocks earlier than `b−l`. Keys and values are projected **before** each attention operation, so they need one layer less history.

To seek block `b`, compute the opening block for the four fixed positions. At `b−28`, compute only the first layer’s K and V. On the next block compute through the second layer’s K and V, then the third, and so on. At `b−1` all 28 layers of the previous tail are exact. Run block `b` normally.

This uses at most **30 × 64 = 1,920 input positions** regardless of the target offset. For a distant seek, only the opening and target blocks need all 28 attention operations. The first 29 blocks can just be replayed from the beginning. The model still pays for recomputation. The bound counts model input positions, excluding decompression and search.

The same argument explains forgetting. Once an edit outside the opening positions has left this dependency range, the local state cannot depend on it. A separate retained page can preserve that information until eviction. In the [two-history test](../runs/distinguish.json), all 56 opening tensors and 66 packed page arrays became identical. The two histories require different correct answers. A deterministic decoder with identical inputs must give the same answer, and a randomized decoder gets the same output distribution.

This argument relies on the fixed block schedule, unchanged opening positions, compact rotary coordinates, unchanged weights and no other recurrent state. Dense attention or feeding retrieved pages back into ingestion breaks the bound. Floating-point equality is checked empirically on MLX.

### Memory at 4M tokens

The [base model](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/8faed761d45a263340a0528343f099c05c9a4323/config.json) has 28 layers, two KV heads and 128 values per head. One BF16 position takes `28 × 2 heads × 128 × 2 (K and V) × 2 bytes = 28,672 bytes`. The 338 BF16 tensors in the checkpoint contain 1,543,714,304 parameters, or 3,087,428,608 bytes.

| Component | Full attention, projected | Local attention on Python |
|---|---:|---:|
| KV positions | 4,194,304 | 92 |
| KV bytes | 120,259,084,288 | 2,637,824 |
| Additional archive (bytes) | — | 2,930,444 |
| Weights + KV + archive (bytes) | 123,346,512,896 | 3,092,996,876 |

These sums count one copy of the weights and one logical cache, before runtime overhead. MB and GB use decimal units. The dense cache alone is exactly 112 GiB. Its size follows from the tensor dimensions. The checkpoint has 131,072 configured positions, so a dense 4M run would require extending it. We [tested stock Qwen at 8K](dense.md) and measured the [whole local process at 4M](../runs/continuous.time). The two attention patterns make different predictions.

### Storage and validation

[The implementation](../experiments/cone.py) stores 65,536 IDs per independently decoded page, plus a directory and checksums. It uses BZip2 on three-byte IDs when smaller, otherwise base-151936 packing in groups of 256. The base spans the model’s embedding rows, including reserved rows. No external dictionary, model outputs, original files or benchmark seed are needed for decoding.

| 4,194,304 IDs | Packed bytes | Plus one 92-position logical BF16 KV |
|---|---:|---:|
| Repetitive English | 1,020,488 | 3,658,312 |
| Python from Transformers 5.25.0 | 2,930,444 | 5,568,268 |
| Uniform random model IDs | 9,028,428 | 11,666,252 |

All 12,582,912 IDs were checked individually. The Python stream concatenates separately tokenized installed package files in sorted path order. Generated source is often repetitive. The measurements apply to these inputs. No third-party source text is distributed here.

To distinguish all length-`N` sequences over `V` symbols, a fixed-size state must have at least `ceil(N × log₂(V) / 8)` bytes. For this input length and 151,936 rows, the lower bound is 9,024,624 bytes. Our worst case is 9,028,428 bytes, including the directory and checksums. A universal 7 MB promise would require restricting the inputs, storing information elsewhere or allowing loss.

One logical KV position takes 28,672 bytes. The 92-position count includes the four opening positions, 24 previous positions and 64 incoming positions. This convention excludes decoder scratch space, overlapping buffers, activations, weights, allocator and object overhead, and any independent reference run. Do not use it as a process RAM estimate.

### Full run on Python source

[The completed audit](../runs/continuous.json) ran all 65,536 blocks of 64 tokens in order, starting from an empty state. The run did not resume from a checkpoint. For each selected block, an independent seek started from compressed IDs and the model weights. It received no KV from the reference. We sampled one block in each of 64 pages and seven fixed positions, including the last block.

| Raw BF16 elements compared at 71 checkpoints | Bounded reconstruction | Short replay control |
|---|---:|---:|
| KV elements differing out of 93,642,752 | **0** | 77,949,751 |
| Final hidden elements differing out of 6,979,584 | **0** | 6,709,112 |
| Blocks matching all tensors | **71/71** | **0/71** |

Each comparison checked all 16 bits, including signed zero. KV includes the four opening positions, the previous tail and the current block. The control processed the opening block, jumped directly to the previous block, then processed the target. It had the correct recent input IDs but missed the earlier influences on their vectors.

Median seek time was 1.2293 seconds at a known block address. The sequential pass including the 71 comparisons took 4,917.57 seconds. MLX reported 3,139,710,048 peak bytes. [macOS `/usr/bin/time -l`](../runs/continuous.time) reported a peak footprint of 3,439,594,592 bytes, a maximum resident set of 3,483,828,224 bytes and 4,945.20 seconds for the command including setup. These memory measurements overlap.

[The short audit](../runs/seek.json) compares three seeks with an uninterrupted 16,384-token reference and seven distant positions with a longer, independent 57-block warm-up. A negative control replays only the previous block following the opening block. It differs at every sampled position. A zero mismatch means all 16 bits of each compared BF16 element agreed.

## Post-compression questions

[Readback](../experiments/readback.py) inserts 4,096 synthetic job records into Python at jittered positions, one per 1,024 tokens. It chooses 32 after packing, seeded from the packed file’s SHA-256. The scorer regenerates expected answers separately.

A query supplies a literal job identifier and names the field to read. The reader scans the compressed pages for the exact token subsequence, reconstructs a 25-position window of local KV, then greedily generates six tokens from that window plus the opening positions and the prompt. This is an explicit search and replay method. Search is linear in total IDs. The model’s reconstruction cost is bounded.

We scored six-digit codes by exact equality and colors by the first field ending at a period or newline. The [raw generations](../runs/readback.json) include any extra text. This separate run used 5,590,884 bytes for the packed IDs and one logical KV working set. The peak process footprint was 3,470,953,616 bytes. All 14 codes and 18 colors in the sample passed. We did not test all 4,096 questions or semantic queries without a job ID.

## Selective recall

[The KV-only approach](../experiments/pages.py) favors uninterrupted sequences of ASCII alphanumeric pieces near prose. This bias helps with fragmented numeric identifiers. Each page contains 20 positions of K and V for all layers, quantized to five bits with affine scales and biases per 64 elements. After ingest, the sealed reader contains only opening KV and page tensors in chronological order.

It compares first-layer value vectors of prompt terms against those in the pages. A cosine above 0.97 counts as a lexical match. Rare matches score higher using squared inverse document frequency. The newest page wins ties. Qwen decodes from one chosen page plus the opening positions. There is no separate text index. Treat these tensors as sensitive because first-layer values can reveal token identity.

| Maximum logical allocation during ingestion | Bytes |
|---|---:|
| One 92-position BF16 KV | 2,637,824 |
| 22 pages × 20 positions × 9,856 bytes | 4,336,640 |
| Selector flags, scores, positions and counters | 392 |
| **Total** | **6,974,856** |

### What changed

| Test | Original rare-span cache | New pages | Full KV |
|---|---:|---:|---:|
| 8K Python, 5 codes | 0/5 | 5/5 | 5/5 |
| 8K Python, 16 codes | 0/16 | 16/16 | 15/16 |
| 64K templated English, 16 codes | 5/16 | 16/16 | — |
| 8K Python, three fresh seeds | 0/48 | 48/48 | 43/48 |

The [three fixed seeds](../experiments/recall.py#L21-L22) came from the first 12 bytes of the implementation commit hash before the trials. They change labels, placements and codes within the same format and background. The Python fixture is the original six files named in [controls.py](../experiments/controls.py). Input digests match across policies. Prompts include the label and answer prefix. Full KV at 8K uses 234,881,024 logical bytes. The new method changes the attention pattern, retention rule, precision and read routing together. A win on this task does not establish general superiority.

Reworded questions with the same label scored 44/48. Reading the newest page regardless of question scored 3/48. An update test selected the later code for 8/8 names. A second template with five- to eight-digit shipment references scored 16/16. Overload retained and answered 22/32 codes. Replacing codes with single color words reduced the score to **2/16**.

[All page predictions](../runs/kv_only/pages.json) · [Matched baselines](../runs/kv_only/matched.json) · [Original controls](../runs/kv_only/controls.json)

## Reproduce

On Apple Silicon, clone KV Rebuild or open your existing checkout.

```bash
git clone https://github.com/enescingoz/kv-rebuild.git
cd kv-rebuild
```

Run from the repository root with [uv](https://docs.astral.sh/uv/) and the BF16 base model. Skip the download if you already have this checkpoint.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
hf download Qwen/Qwen2.5-1.5B --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --local-dir "$HOME/models/Qwen2.5-1.5B"

mkdir -p results
CHECK_MODEL=1 python -m unittest discover -s experiments -v
python experiments/distinguish.py
```

The [two-history test](../runs/distinguish.json) changes one access code. Both KV-only replies should be `490918`. Rebuilding from the archive should recover `162534` and `973821`. To run the tests without weights, omit `CHECK_MODEL=1`.

### Short runs and comparisons

Use a fresh filename for each run. Generated files in `results/` stay local. The [recorded outputs](../runs/) are kept separately.

```bash
python experiments/check_seek.py --sequential 16384 --out results/check.json
python experiments/readback.py --out results/readback.json
python experiments/recall.py --suite reference --extra
python experiments/recall.py --suite seeds --extra
python experiments/recall.py --suite compare
python experiments/recall.py --suite stress
```

See the dedicated instructions for [paired lookups and state recovery](replay.md#reproduce), [stock Qwen](dense.md#reproduce) and the [original KV-only experiment](kv-only.md).

### Continuous audit and restart

For the longer comparison, run the following from the repository root. It checks one seeded position per 65,536-token page plus fixed boundary cases. It compares all 56 BF16 key and value tensors and the final hidden states at each sampled block.

```bash
/usr/bin/time -l python experiments/check_seek.py --sequential 4194304 --out results/full.json --progress results/full.progress.json
```

If interrupted, rerun the same command. After each page the audit saves scores, timing and a digest of the 28-position carry in a local progress file. It stores no KV tensors or text. A restart regenerates the input, checks the model, code and input fingerprints, reconstructs the previous carry with one bounded seek and compares its raw BF16 digest before continuing. At most one unfinished page needs repeating. The result lists restart boundaries in `resumed_at`. Use new output and progress paths for an independent uninterrupted run.

The model runs used Apple M5, 32 GB, Python 3.12 and the pinned dependencies. The JSON records are measurements from this machine. Timing and low-precision computation can vary.

## Related work

[Mistral 7B](https://arxiv.org/abs/2310.06825) describes how a bounded attention window expands over layers. [StreamingLLM](https://arxiv.org/abs/2309.17453) retains opening tokens. [Quest](https://arxiv.org/abs/2406.10774) selects KV pages at query time. [RULER](https://arxiv.org/abs/2404.06654) examines the gap between simple retrieval and broader context use. We make no priority claim for those ideas.
