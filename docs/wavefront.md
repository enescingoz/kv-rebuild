# One distant block, one layer at a time

[Wavefront replay](../experiments/wavefront.py) recovers the same local hidden and KV tensors as an [ordinary seek](method.md#why-a-seek-works) on the tested inputs. It changes the order of computation for **one known address**. [Multi-seek](seek_many.md) addresses a different case, reuse across nearby targets.

## What changes?

- Reconstruct the four opening positions from the original first block. Read the target and its 28 predecessors.
- At layer 1, compute keys and values for all 29 blocks. The oldest contributes its final 24 positions to the next block, then drops out. Compute 28 independent causal attention results together.
- At each subsequent layer, one more block drops out. At layer 28 only the target needs an attention result. Keep just the target's KV for each layer and normalize the last hidden state.
- Submit each layer asynchronously to MLX. The benchmark explicitly synchronizes before and after every timed seek.

This replaces **406 separate attention calls** in the dependency region with **28 batched calls**. Both methods also perform 28 opening-block calls. Both process the same 1,920 input positions at a distant address and perform the same number of per-block attention calculations. The tradeoff is more temporary memory while several blocks are in flight.

## Why keep each linear projection separate?

The original fully batched prototype disagreed with the reference in the first layer. On our M5, projecting even two blocks together could alter BF16 results. The revised code passes one block at a time to each linear layer, preserving the reference shape, then batches the per-block attention. The attention rows have separate sinks, tails and causal masks. There is no attention between unrelated rows.

Bitwise agreement is an empirical test on this MLX version and hardware. Check parity on another system before relying on it. The default seek remains unchanged.

## Reproduce

Follow the [setup instructions](method.md#reproduce). Use a new output path for each run.

```bash
mkdir -p results
CHECK_MODEL=1 python -m unittest discover -s experiments -p test_wavefront.py -v
python experiments/wavefront.py --out results/wavefront.json
```

- The default benchmark verifies all 4,194,304 IDs from the Python corpus and warms both implementations. It tests the first distant block, ten seeded intermediate addresses and the last block.
- It alternates method order. Timing includes decoding the compressed pages and materializing all requested tensors. Loading the model, packing source and comparing the results happen outside the timed calls.
- `median_paired_ratio` is the median of the reference time divided by wavefront time at each address. `peak_mlx_bytes` includes the loaded model and any reference retained for the comparison. `extra_mlx_bytes` subtracts active allocations already present before the call. Neither measures the whole process footprint.
- Use `--source noise` for random IDs, `--tokens 65536` for a smaller archive or `--contended` to flag a shared GPU. A BF16 discrepancy writes a failed report and exits nonzero.

## Standalone results

**Use ordinary reconstruction by default for one address.** On the [standalone run](../runs/dev/wavefront.json) with other benchmark jobs stopped, wavefront was faster at only 4 of 12 positions. It matched all 17,006,592 BF16 values and used more temporary memory.

| Same 12 addresses | Ordinary | Wavefront |
|---|---:|---:|
| Median time per seek | **904 ms** | 919 ms |
| Peak MLX allocation | **3.14 GB** | 3.26 GB |
| Largest increase above pre-call allocation | **45.9 MB** | 174.8 MB |

The median paired speed ratio was 0.97×. This small test found no standalone advantage from changing the order of computation. The shared-GPU result below did not carry over to this setting.

## Shared-GPU pilot

The [recorded run](../runs/dev/wavefront-contended.json) used Qwen2.5-1.5B BF16 and MLX 0.32.5 on an M5 while another inference job shared the GPU. All **17,006,592 BF16 values** across 12 target blocks matched ordinary reconstruction. This checks against the existing seek implementation, with no new continuous 4M reference in this test.

| At 12 known addresses in 4,194,304 Python tokens | Ordinary | Wavefront |
|---|---:|---:|
| Median time per seek | 2.59 s | 1.68 s |
| Peak MLX allocation | 3.14 GB | 3.26 GB |
| Largest increase above pre-call allocation | 45.9 MB | 174.6 MB |
| Faster at | 2/12 | 10/12 |

Median paired speedup was **1.43×**. The speedup uses ratios from matched addresses. The hardware was busy, so timings are preliminary and should be compared within this run. The implementation changes both attention batching and MLX submission timing. This test cannot separate their individual effects.

## Does asynchronous submission alone help?

The [24-position control](../runs/dev/async-submit.json) keeps the ordinary block and layer order. Only the wait between predecessor blocks changes. The final result is fully materialized before the timer stops.

- Median seek time was **896 ms** with the ordinary implementation and **893 ms** with asynchronous submission. The latter won 13/24 trials. This is too small and inconsistent a difference to recommend changing the default.
- All 34,013,184 BF16 values matched. Peak MLX allocation was 3.14 GB for both methods.
- Reproduce with `python experiments/wavefront.py --async-only --sample 24 --out results/async-submit.json`. In code, pass `async_submit=True` to `cone.seek`.
