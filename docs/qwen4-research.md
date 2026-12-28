# Can we avoid work without changing predictions?

## Restart inside a generated reply

[Rewind at 512K](qwen4-rewind.md) covers 557 restart positions, including
three alternate continuations. It compares stored inputs, projected updates
and replay through the model.

## Speculative execution

[SP-MoE](https://arxiv.org/abs/2510.10302) studies expert prefetch during verification.
[SpecFit](https://arxiv.org/abs/2610.15417) prices expert transfers when choosing a draft subtree.
Our question is whether accounting for the historical KV blocks as well changes which proposals are worth verifying on a Mac.

First check how much traffic a perfect rejection predictor could avoid immediately.
Replay the [512K chat logs](../runs/qwen4/524288/chat/joint) with NumPy and the experiment dependencies.

```sh
PYTHONPATH=experiments python3 -m qwen4_lowram.speculation_cost
```

| Chat | Passes after prefill | Rejected second rows | Expert + KV reads (GB) | Extra KV (GB) | Extra expert upper bound (GB) |
|---|---:|---:|---:|---:|---:|
| Coding | 86 | 10 | 36.41 | 0.189 | 3.626 |
| Correction | 243 | 63 | 98.72 | 1.009 | 19.041 |
| Handover | 101 | 29 | 41.63 | 0.502 | 9.937 |

The 430 passes committed 757 predictions. Another 14 came from prompt prefill.
For a rejected pair the first row remains necessary. Subtract its KV bytes from the pair union.
Every row requests eight experts at each of 40 layers. Subtract that fixed demand from
the expert union and cap the difference by actual file requests, since some extra
experts may already be resident. The logs lack per-row cache hits.

Across these chats, rejected drafts account for 0.96% of the combined logical reads
from KV alone and at most 19.41% including experts. These are local savings at fixed
cache contents. Future evictions, physical SSD traffic, synchronization and timing
can differ. Even a small random read can stall the GPU. Measure wall time before
changing the scheduler.

## Interior edits

[PatchKV](https://arxiv.org/abs/2609.26219) estimates which suffix blocks to repair.
[SMem](https://arxiv.org/abs/2609.32395) makes blocks independent by changing the architecture.
We test the unmodified Qwen4 checkpoint. A one-token replacement keeps positions fixed.
If a cached row differs after fresh processing, blindly retaining that row fails exact
state recovery. Equality of a few rows alone cannot certify a safe restart.

Use the model and MLX environment from [the live setup](qwen4-live.md).

```sh
PYTHONPATH=experiments:$PYTHONPATH python -m qwen4_lowram.edit_probe --model "$M"
```

The probe uses a temporary directory, 256-token chunks and a deterministic generated log.
Each pair in the output gives the number of changed K/V rows and first changed
zero-based index for one sparse layer. The recurrent count compares final state tensors.
The decoder compares token IDs and hidden and logit digests for ordinary and paired runs
from the same checkpoint. Both share a process and warm caches. Peak bytes cover the
whole experiment. Timing is exploratory and includes no claim of independent replication.

### First edit results

| Replacement | Changed KV rows across 10 layers | Changed final recurrent layers | Final logits |
|---|---:|---:|---|
| None | 0 / 40,960 | 0 / 30 | Equal |
| Position 512 | 35,840 / 40,960 | 30 / 30 | Different |
| Position 4,064 | 320 / 40,960 | 30 / 30 | Different |

Every layer first differed at the replacement itself. For this particular example,
any implementation storing a complete replacement cache in the same fixed-size
row layout must update at least 35,840 row locations for the early edit. An
algorithm leaving even one of those rows unchanged cannot produce the reference
cache. This says nothing about how many arithmetic operations are necessary.
It leaves open sparse byte patches, lazy evaluation and changes that preserve
only greedy outputs. The two examples do not establish a universal lower bound.

### Paired decoding failed the strict check

The [edit run](../runs/qwen4/research/edits.jsonl) stopped on the first decode
mismatch. A [diagnostic rerun](../runs/qwen4/research/paired.jsonl) with
`--decode-only` rebuilt the same synthetic prefix and checked both prompts.
Offsets in the log start at zero. The command deliberately exits nonzero on drift.

| Prompt | Single → paired tok/s | Passes after prefill | Greedy IDs equal | First different hidden row and logits |
|---|---:|---:|---:|---|
| Story | 4.50 → 5.84 | 63 → 40 | 64/64 | Prediction 47 |
| Python | 5.83 → 6.65 | 63 → 34 | 64/64 | None |

These compare two disk-backed paths and use no independent resident reference.
Ordinary generation always ran first. Do not infer a general speedup from two
short runs. The story disproves universal bit equality between these paths.
Before expanding to longer prefixes, locate the first differing layer and test
separate attention, recurrent updates and expert reductions under the same inputs.

### Can a changed row still save storage?

For the edit at 512, [per-layer measurements](../runs/qwen4/research/edit512.json)
cover the 3,584-token suffix only. Of 73,400,320 K/V bytes, 27,811,337 stayed
identical. The probe separates byte planes before zlib and round-trips each
layer with a byte equality check.

| Encoding | Payload bytes |
|---|---:|
| Compressed replacement | 52,041,363 |
| Compressed bitwise XOR with old rows | 44,492,446 |
| Compressed unsigned 16-bit difference modulo 65,536 | 44,808,647 |

XOR saved 14.5% against compressed replacement for this edit. It requires
retaining the original cache. These counts omit index and recurrent states,
metadata and the base version. All replacement tensors were computed first.
This result concerns storage of multiple versions only.

### Fix for prediction 47

At zero-based layer 15, both paths agreed on the attention result. One
attention injection gate differed, changing 237 residual elements. The paired
verifier now projects the small injection gates one row at a time for both
residual connections while batching the mixing projections. The earlier
failure above describes the code at commit 0ac054f.

[Post-fix rerun](../runs/qwen4/research/gate.jsonl) using the command above
with `--decode-only` matched all 128 token, hidden and logit checks. The story
ran at 6.33 versus 8.68 tok/s and the parser at 6.00 versus 8.65 tok/s
(single then paired). This is a regression check, not proof of equivalence
for all prompts or hardware. The original 512K measurements predate this change.

A separate read-only check on a private 100,282-token live session used the
same story prompt, 16 workers, 32 slots and 128 predictions. The combined
token/hidden/logit digests agreed. Paired first reached 5.77 tok/s at 6.26 GB
peak versus 5.75 tok/s at 5.62 GB for ordinary decoding. No meaningful speed
gain here. This local observation depends on an unpublished session.
