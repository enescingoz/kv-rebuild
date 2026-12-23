# Recover several local states in one pass over the requested blocks

[seek_many](../experiments/seek_many.py) rebuilds final hidden states and **pre-eviction KV** at known block addresses. Nearby targets share the exact intermediate computation. Distant targets use ordinary [independent reconstruction](method.md#why-a-seek-works).

## Use it

With `experiments/` on your Python path, a loaded model and a `cone.Tape`:

```python
from seek_many import seek_many

# Block 0 covers token offsets 0–63. Results arrive in ascending order.
for block, (hidden, kv) in seek_many(model, tape, [103, 100, 101, 103, 5000]):
    print(block, hidden.shape, kv.size)  # visits 100, 101, 103, 5000
```

- The planner validates all addresses, sorts and deduplicates. A final partial block cannot be requested.
- Consume each result immediately. The planner stores one address and gap per distinct target. The number of live tensor states is bounded if the caller releases previous outputs.
- No model weights, KV, or generated continuations are written to disk. The usual 92-position logical KV limit applies to one full state. Temporary buffers, concurrent states and comparisons use additional RAM.

## How reuse works

Suppose the last requested block was `b` and the next is `b + g`.

- **One block apart.** Retain the four opening positions plus the latest 24. Process the next 64 IDs normally.
- **Two to 28 blocks apart.** Start from that same carry. The last predecessor needs K and V through layer 28. Its predecessor only needs K and V through layer 27. Work backwards one layer per block. Run the resulting schedule forwards using the [original frontier calculation](../experiments/cone.py) at depths `30 − g, …, 28`. At each depth, skip the last attention and MLP because the keys and values already exist. Run the target block at full depth.
- **More than 28 blocks apart.** The previous target has left the new target’s dependency range. Start a fresh seek from the archive.

The intermediate tensors retain their original shapes and compact rotary positions. This argument applies to KV Rebuild’s local attention schedule. It assumes a single unchanged model and token archive.

## Paired benchmark

Follow [setup](method.md#reproduce) and run from the repository root.

```bash
mkdir -p results
python experiments/seek_many.py --out results/seek-many.json
```

The test packs and verifies all 4,194,304 Python token IDs. After warming the model it compares each result with a separate `cone.seek` call, including every raw BF16 bit in all 56 KV tensors and the final hidden states. The timing sums synchronized per-target calls, excluding comparison. The two paths alternate first place within each trial and reverse order on the next trial. Use `--repeats` to change the default of two trials and `--contended` to flag concurrent GPU workloads.

| Six targets | Independent | Planned |
|---|---:|---:|
| Clustered, model input positions | 11,520 | 2,624 |
| Clustered, full block layers | 2,604 | 732 |
| Clustered, KV-only block layers | 168 | 34 |
| Dispersed, model input positions | 11,520 | 11,520 |
| Dispersed, full block layers | 2,604 | 2,604 |
| Dispersed, KV-only block layers | 168 | 168 |

Clustered addresses span 12 blocks across the midpoint page boundary at offsets 0, 1, 2, 4, 7 and 11 from block 32,767. Dispersed targets end at roughly each sixth of the archive. One target belongs to both groups. A full block layer includes attention and the MLP for 64 positions. A KV-only layer stops after key and value projection. These are structural work counts, independent of runtime and page decoding.

## Standalone timings

The [standalone comparison](../runs/dev/seek-many.json) repeated each workload three times on the same machine after the other benchmark jobs finished. Reproduce with `--repeats 3`. Each time covers all six requests with the model and archive already open.

| Median batch time | Independent | Planned | Speed ratio |
|---|---:|---:|---:|
| Clustered | 5.739 s | **1.592 s** | **3.61×** |
| Dispersed | 5.506 s | 5.513 s | 1.00× |

All **51,019,776 BF16 values** matched across the 36 comparisons. The same 11 distinct addresses were used throughout. This speedup depends on how close the requested blocks are. It does not apply to one isolated lookup or every group of six.

## Shared-GPU pilot

The [recorded pilot](../runs/dev/seek-many-contended.json) used Qwen2.5-1.5B BF16 on MLX while another long inference job shared the GPU. Times below are medians of two trials per group. Treat them as preliminary.

| Six requested blocks | Independent | Planned | Ratio |
|---|---:|---:|---:|
| Clustered | 11.25 s | 3.35 s | 3.36× |
| Dispersed | 11.86 s | 11.78 s | 1.01× |

Both groups matched the independent seeks **bit for bit**. The 24 comparisons across 11 distinct block addresses checked 34,013,184 BF16 values including repeated trials. Dispersed requests still perform six independent seeks, so a small timing difference there is expected noise. These checks measure reconstruction at supplied addresses. They do not test how to find an answer.

The opt-in test below also checks the opening block, out-of-order and repeated inputs, and gaps of 1, 2, 27, 28 and 29 blocks on a separate stream of seeded random IDs.

```bash
CHECK_MODEL=1 python -m unittest discover -s experiments -p test_seek_many.py -v
```
