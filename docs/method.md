# Local attention over 4M tokens

**We recovered every input ID and rebuilt 71 sampled local states bit for bit.** The model processed 64 tokens at a time. It could revisit an earlier passage by reading the archive and rebuilding the state at that point.

[Set up MLX](#reproduce) · [Run the audit](#continuous-audit-and-restart) · [Time a lookup](replay.md) · [Compare full attention](full_reference.md)

## Memory at 4M tokens

| What we measured | Size | What it includes |
|---|---:|---|
| Token archive | 2.93 MB | All 4,194,304 Python token IDs |
| Active KV | 2.64 MB | 4 opening positions, 24 recent positions and 64 incoming positions |
| **Archive + active KV** | **5.57 MB** | 5,568,268 bytes combined |
| **[Peak process memory](../runs/continuous.time)** | **3.44 GB** | Model weights, buffers and runtime during the local audit |

A BF16 cache position uses 28 layers × 2 KV heads × 128 values × 2 tensors × 2 bytes = **28,672 bytes**. Keeping all 4M positions would take **120.26 GB** for KV, or **123.35 GB** with weights. That is a projection. Qwen’s [configured limit](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/8faed761d45a263340a0528343f099c05c9a4323/config.json) is 131,072 positions.

## Storage and validation

The [archive](../experiments/cone.py) divides the stream into 65,536-ID pages. Each page stores a checksum and uses either bzip2 or a fixed-size encoding, whichever is smaller. The [independent decoder](../experiments/attention_inputs.py) compared all Python IDs with [961 freshly tokenized files](../runs/research/inputs-4194304.json).

| 4,194,304 IDs | Packed bytes | Plus one 92-position logical BF16 KV |
|---|---:|---:|
| Repetitive English | 1,020,488 | 3,658,312 |
| Python from Transformers 5.25.0 | 2,930,444 | 5,568,268 |
| Uniform random model IDs | 9,028,428 | 11,666,252 |

The [three inputs](../runs/continuous.json) all decoded exactly. Size depends on the data. Even a perfect fixed-size code needs at least 9,024,624 bytes to distinguish every possible 4M sequence over Qwen’s 151,936 embedding rows.

## Why a seek works

Each layer can read the current block, the previous block’s tail and the four fixed opening positions. Going back one layer can therefore add at most one earlier block to the required input.

- For a known position, replay the opening block, up to 28 preceding blocks and the target block. That covers at most **30 × 64 = 1,920 positions**.
- Compute only the layers that can affect the target. The [control](replay.md#restoring-a-known-block) computes all layers on the same inputs.
- Older information outside that range can disappear from the active cache. The archive lets us reopen it. On [8,192 Python tokens](../runs/comparisons/dense.json), stock Qwen predicted 87.44% of next tokens correctly and local attention predicted 78.10%.

## Full run on Python source

We processed 65,536 blocks in order. At one position per page and seven fixed positions, a separate replay started with the archive and weights. The short control used only the opening, previous and target blocks.

| Raw BF16 elements compared at 71 checkpoints | Bounded reconstruction | Short replay control |
|---|---:|---:|
| KV elements differing out of 93,642,752 | **0** | 77,949,751 |
| Final hidden elements differing out of 6,979,584 | **0** | 6,709,112 |
| Blocks matching all tensors | **71/71** | **0/71** |

[All 71 comparisons](../runs/continuous.json) checked the raw BF16 bits. The stream and checks took **82 minutes**. Rebuilding one known block took **1.23 s** at the median. Finding a passage adds search time.

## Reproduce

Use an Apple Silicon Mac, Python 3.12, [uv](https://docs.astral.sh/uv/) and the BF16 base model. The published run used a 32 GB M5 MacBook Air. Start in the repository root.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
hf download Qwen/Qwen2.5-1.5B --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --local-dir "$HOME/models/Qwen2.5-1.5B"
mkdir -p results
```

Skip the download if you have that revision. Use new output paths for fresh runs. The [small demo](../experiments/distinguish.py) changes one access code. The cache alone answers `490918` both times. Replay recovers `162534` and `973821` in the [recorded run](../runs/distinguish.json).

```bash
python experiments/distinguish.py
python experiments/compare_dense.py --out results/dense.json
```

## Continuous audit and restart

```bash
/usr/bin/time -l python experiments/check_seek.py --sequential 4194304 \
  --out results/full.json --progress results/full.progress.json
```

Repeat the same command after an interruption. The [auditor](../experiments/check_seek.py) checks input, code and model fingerprints, reconstructs the last saved state and verifies its digest before continuing. It repeats at most one unfinished page.

For a shorter run, use `--sequential 16384` with fresh output and progress paths. [Check the published numbers without a model](benchmarks.md#check-the-numbers).
