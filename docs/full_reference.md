# Checking predictions after every input token

**Where does the prompt start?** The [earlier benchmark](segmented_dense.md) reserved the final 512 positions for prompts. The new `--after` option appends each question after the last archived token. With a 262,144-token input, the first new token has zero-based position 262,144.

[Benchmarks](benchmarks.md) · [Independent reference](../experiments/full_reference.py) · [Packed reader](../experiments/packed_probe.py) · [Reproduce](#reproduce)

## How can we check an entire prefix?

1. **Run the reader first.** A new process verifies the token archive, reloads the final 512 positions for a consistency check and runs three separate four-step greedy continuations from the complete cache. No earlier transformer pass is repeated for these questions. Each prediction reads the full KV prefix.
2. **Build a reference separately.** In the from-zero mode, regenerate all input IDs from source. Load MLX-LM's original Qwen decoder blocks in order with a regular, two-head `KVCache`. Compute every 512-position block with the original causal mask. This process receives no packed files, saved hidden states or historical KV. It compares both KV digests at every layer and the normalized final block and its last-position logits.
3. **Check every step.** To avoid storing a second full cache, evaluate each proposed continuation one layer at a time. The reference gets the question and the earlier proposed IDs as inputs. It computes the argmax, all vocabulary scores and normalized hidden states itself. The first prediction depends only on the question and prefix. Every subsequent step is valid only if all earlier choices matched. A single mismatch fails the run.
4. **Optional extension.** A later audit can load an earlier prefix from disk when all 56 decoded tensors match a separate full-width reference. The script checks each tensor before use and recomputes every new position. An anchored audit depends on the earlier reference. Its report gives the anchor hash and the number of new positions.

The verifier checks agreement with **MLX-LM on the same device and precision**. Both paths use MLX kernels and the same BF16 checkpoint. Agreement says nothing about whether the generated text answers a question correctly.

**Larger test.** The [262,144-token audit](extended_cache.md#independent-check) recomputed the full prefix from the original source and matched every layer and sampled prediction under explicitly extrapolated positions.

## Does the verifier agree with an ordinary stock run?

| 2,048-token control | Compared with stock | Peak process |
|---|---|---:|
| [Stock run through 2,560](../runs/research/stock-2560.json) | Branch at 2,048 with ordinary MLX-LM cache | [3.77 GB](../runs/research/stock-2560.time) |
| [Packed reader after 2,048](../runs/research/probe-2048-after.json) | 12/12 predictions, hidden and logit fingerprints | [1.20 GB](../runs/research/probe-2048-after.time) |
| [Full-width reference from position zero](../runs/research/audit-2048.json) | Same 12/12 and all 28 layer hashes from the [2,048 control](../runs/research/segment-reference.json) | [1.10 GB](../runs/research/audit-2048.time) |
| [Anchor from stock at 1,024](../runs/research/stock-1024.json) | Supplies independent hashes of the first 1,024 positions | [3.71 GB](../runs/research/stock-1024.time) |
| [Full-width check from 1,024](../runs/research/audit-anchored.json) | Same 12/12 and all 28 layer hashes, 1,024 new rows | [1.09 GB](../runs/research/audit-anchored.time) |

## Reproduce

Start with the [two-segment example](segmented_dense.md#reproduce). Use a separate output file for each run. Capture memory with `/usr/bin/time -l -o results/name.time` before each Python command on macOS.

```bash
for n in 1024 2560; do
  python experiments/dense_reference.py --tokens "$n" --steps 4 --out "results/stock-$n.json"
done
build=results/segment-smoke.json
probe=results/probe-2048-after.json
python experiments/packed_probe.py --build "$build" --directory results/segment-smoke \
  --after --out "$probe"
python experiments/full_reference.py --build "$build" --probe "$probe" --out results/audit-2048.json
python experiments/full_reference.py --build "$build" --probe "$probe" --anchor results/stock-1024.json \
  --directory results/segment-smoke --out results/audit-anchored.json
```

### Restart a long reference pass

Add `--checkpoint results/reference-state --checkpoint-layers 4` to the reference command. Repeat the command with the same input files after an interruption. The [checkpoint writer](../experiments/reference_checkpoint.py) saves the hidden rows for the active input and the three private continuations. Before resuming it verifies the implementation, input hashes, completed layer digests and saved rows. Use a separate private checkpoint directory for each prefix. A resumed process reports its own elapsed time and the depth it restored.

We tested this with the 2,048-token control. The [initial pass](../runs/research/checkpoint-2048.json) saved every seven layers and [peaked at 1.10 GB](../runs/research/checkpoint-2048.time). A [second process](../runs/research/restart-2048.json) reopened layer 28. It [peaked at 0.63 GB](../runs/research/restart-2048.time). Both reports contain the same layer fingerprints and predictions. To repeat this test, run the from-zero reference command twice with `--checkpoint results/private-check --checkpoint-layers 7` and a new report name each time.

Run `python3 experiments/test_research_results.py` to check the archived digests without loading the model. The [failure tests](../experiments/test_full_reference.py) cover wrong offsets, corrupted anchors, invalid extrapolation and changed early predictions.

## Try a private token stream

The [stock run](../experiments/dense_reference.py), [packed builder](../experiments/segmented_dense.py) and [full-width auditor](../experiments/full_reference.py) accept the same `--ids` file. Use raw little-endian unsigned 32-bit Qwen2.5 IDs, one per token, with no header. The scripts read the requested prefix and reject a short file. Keep inputs, caches and results private. Reports include hashes and generated token IDs.

This example uses the first 2,048 IDs and independently checks the standard prompts. Set `ids` to a file with at least that many IDs. To convert a short UTF-8 text with the base tokenizer, use the following local command.

```bash
mkdir -p results/private
ids=results/private/session.u32le
python - "$HOME/models/Qwen2.5-1.5B/tokenizer.json" my-text.txt "$ids" <<'PY'
import sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
values = tok.encode(Path(sys.argv[2]).read_text(encoding="utf-8"), add_special_tokens=False).ids
with open(sys.argv[3], "xb") as f:
    np.asarray(values, dtype="<u4").tofile(f)
print(len(values), "token IDs")
PY
root=results/private
python experiments/dense_reference.py --tokens 1024 --ids "$ids" --out "$root/native.json"
python experiments/segmented_dense.py --tokens 2048 --segment 1024 --ids "$ids" \
  --native "$root/native.json" --directory "$root/cache" --out "$root/build.json"
python experiments/packed_probe.py --directory "$root/cache" --build "$root/build.json" \
  --after --out "$root/after.json"
python experiments/full_reference.py --ids "$ids" --build "$root/build.json" \
  --probe "$root/after.json" --out "$root/check.json"
```

To ask your own question, rerun the probe with `--prompt`, a new output file and up to 64 steps. This is the base completion model. The separate audit compares only the three fixed prompts. The [private stream test](../experiments/test_private_stream.py) uses random IDs and checks that changing one source ID invalidates the comparison.

## Check several prefix lengths in one pass

**24/24 predictions and 3,646,464 logits matched by digest** in the [two-length pilot](../runs/research/prefix-audit-262144.json). The verifier used **[1.04 GB peak process memory](../runs/research/prefix-audit-262144.time)** and 15.41 s including opening and checks. The separate [262,144-token reference](../runs/research/audit-262144.json) computed every layer from position zero.

| After this many input IDs | Candidate process peak | Predictions checked | Hidden values checked |
|---|---:|---:|---:|
| [131,072](../runs/research/probe-131072-after.json) | [1.35 GB](../runs/research/probe-131072-after.time) | 12/12 | 66,048 |
| [262,144](../runs/research/probe-262144-after.json) | [1.39 GB](../runs/research/probe-262144-after.time) | 12/12 | 66,048 |

The two individual generation runs requested 101.53 GB of logical KV reads across the six questions. After file validation, the verifier read **5.64 GB** once to check the proposed IDs for all six questions. These are different tasks. The candidate cannot assume the next three generated IDs in advance. File checks, reopening the previous block and computing the reference are excluded from this byte comparison.

The [prefix auditor](../experiments/prefix_audit.py) accepts a full-width reference computed from position zero. Each layer reloads the two heads of K and V and verifies their entire byte sequences against that reference by digest. It then runs the original decoder block on three prompts at each length, longest first.

1. At each shorter length, trim the reference cache and verify both tensor digests against that prefix’s build. Discard the prompt suffix after every branch. Processing lengths in descending order protects the data still needed by later branches.
2. Compare the hidden states, full vocabulary logits and greedy predictions at each of four steps. Previous predicted IDs supply the inputs for subsequent steps. An incorrect first choice invalidates the whole check.
3. Require one complete read of the packed KV payload for the decoder, in addition to the integrity pass at open. This verifies proposed continuations. It does not make four unknown greedy predictions available in a single pass.

Run the [262,144-token reference](extended_cache.md#independent-check) from zero. Before extending the directory beyond 131,072, save a probe with the questions placed after that entire input. Even the first question here crosses the configured context limit.

```bash
dir=results/long
# At 131,072, before extending the cache
python experiments/packed_probe.py --directory "$dir" --build results/seg-131072.json \
  --after --extrapolate --uncached --out results/probe-131072-after.json

# After the 262,144-token build, probe and from-zero audit
python experiments/prefix_audit.py --directory "$dir" --extrapolate \
  --control results/audit-262144.json \
  --pair results/seg-131072.json results/probe-131072-after.json \
  --pair results/seg-262144.json results/probe-262144-after.json \
  --out results/prefix-audit-262144.json
```
