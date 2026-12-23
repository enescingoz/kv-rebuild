# First prediction at the end of a 4M-token archive

Can a fresh process start at a **known block** without running Qwen on all preceding tokens? Under the [local attention schedule](method.md#why-a-seek-works), the opening block plus the final 29 blocks suffice. The model processes at most **1,920 input positions** for one seek. Building the archive still reads and tokenizes the entire source.

## Results on an M5 MacBook Air

The [recorded run](../runs/dev/direct.json) rebuilt the last block before any other Qwen operation on the input. All 4,194,304 token IDs matched the regenerated source. Its digest also matches the Python input in the [continuous audit](../runs/continuous.json).

| Stage | Time |
|---|---:|
| Load tokenizer, tokenize and pack source, write 2.93 MB file | 8.66 s |
| Launch new process to first predicted ID | 4.95 s |
| ↳ Load model, included above | 3.66 s |
| **From source to first prediction** | **13.61 s** |
| 12 additional known addresses, median / p95 | 1.09 s / 1.57 s |

The worker peaked at 3.43 GB including verification. These are timings from one run. The earlier 82-minute audit included an uninterrupted forward pass and 71 checks, a different workload.

| Reference | Greedy tokens matched | BF16 logits matched | Last 64 tokens alone, greedy matches |
|---|---:|---:|---:|
| Sequential, through 8K | 96/96 | 14,585,856/14,585,856 | 51/96 |
| Longer local replay, 1M, 2M and 4M | 96/96 | 14,585,856/14,585,856 | 50/96 |

The last-block control also produced all 32 of the same IDs at the 4M endpoint, yet 4,799,100 of its 4,861,952 score values differed. Testing just the selected tokens can hide large differences in the internal computation.

## Check against a continuous run from token zero

A [fresh reference run](../runs/dev/continuous-full.json) using the synchronous implementation at commit `902be69` fed all 65,536 blocks to Qwen in order. At each checkpoint the [verifier](../experiments/verify_continuations.py) independently rebuilt the last block from token IDs. Both states then generated 32 greedy predictions. A digest check verified that neither continuation changed the reference stream's retained KV.

| Tokens processed | Rebuilt predictions matched | Last 64 tokens alone matched |
|---:|---:|---:|
| 65,536 | 32/32 | 2/32 |
| 524,288 | 32/32 | 32/32 |
| 1,048,576 | 32/32 | 4/32 |
| 2,097,152 | 32/32 | 14/32 |
| 3,145,728 | 32/32 | 30/32 |
| 4,194,304 | 32/32 | 32/32 |
| **Total** | **192/192** | **114/192** |

- **Bitwise comparison.** All 7,913,472 KV values, 589,824 final hidden values and 29,171,712 BF16 logits matched. The control differed in 28,946,118 logits.
- **Independent cross-check.** The 1M, 2M and 4M reference logit digests agree with the earlier opening-plus-suffix test. The [regression test](../experiments/test_verify_continuations.py) compares the reports. These shared checkpoints should not be counted twice.
- **Memory and time.** The [process](../runs/dev/continuous-full.time) peaked at 3.48 GB. Verifying the entire stream took 73 minutes including setup, under varying concurrent load. Answering at a known block skips this pass.
- **Scope.** This validates six sampled continuations of a single Python stream with local attention. The 1,920-position limit applies to rebuilding one state. It excludes generating the subsequent predictions. For the quality gap with stock attention, see the [8K comparison](dense.md).

## Reproduce

Follow [setup](method.md#reproduce), then run the [benchmark](../experiments/direct_seek.py) from the repository root with a fresh output path.

```bash
mkdir -p results
python experiments/direct_seek.py --out results/direct.json
# Optional full sequential validation, about 73 minutes on the test machine
python experiments/verify_continuations.py --out results/continuous-full.json
```

- The parent packs Python from the installed Transformers package into a temporary archive. It loads the tokenizer only. No hidden states, KV or answers are saved.
- The child loads Qwen2.5-1.5B BF16, opens the archive, seeks directly to the final block and returns the next greedy token ID. The timing ends when the parent receives that ID. Filesystem caches may be warm.
- The child then times 12 seeded seeks, each from the archive with the model loaded. Each timing includes page decoding and synchronized reconstruction. Next-token scoring is excluded here.
- Validation follows the timed work. The original final block state is retained and compared directly. The parent regenerates the source IDs and checks each against the reopened archive before removing the temporary file.

## What counts as a match?

| Prefix length | Reference |
|---|---|
| 2,048 · 4,096 · 8,192 | One uninterrupted local run starting at token zero |
| 1,048,576 · 2,097,152 · 4,194,304 | Opening block, then 57 consecutive blocks ending at the target, all layers |

The second reference deliberately starts its suffix with an unrelated previous tail. The influence of this tail expires within the 28-layer dependency range. Both paths share the local attention implementation. The [earlier 4M audit](method.md#full-run-on-python-source) compared local states. The separate six-checkpoint validation above tests continuations against a full sequential reference.

Each comparison covers every pre-eviction KV and final hidden value, then all BF16 logits and generated IDs for 32 greedy predictions. After retaining the four opening and latest 24 positions, each decoder appends its own predictions one at a time. The control starts from the last 64 tokens alone. Matching outputs across these correlated steps measures reproducibility. Question answering and full-attention equivalence are separate tests.

## Reading the JSON

- `build_s` spans tokenizer load through archive write. `first.launch_s` spans worker launch through receipt of the first ID. `first.build_and_launch_s` includes both, excluding parent interpreter startup and verification.
- `median_seek_s` and `p95_seek_s` summarize the warm sample. `checks` separates disagreements by tensor, generated ID, logit and control. A mismatch against the reference writes a failing report and exits nonzero.
- `logical_kv_bytes` counts one pre-eviction state. `first.peak_mlx_bytes` covers MLX allocations through the first prediction. On macOS, `worker_peak_footprint_bytes` comes from `/usr/bin/time -l` for the entire child including verification. Resident memory and MLX can overlap. The parent has its own peak and these measurements should not be added.
