# Dynamic KV retrieval with full-attention verification

**2,097,152 tokens · 4.22 GB peak · 12/12 predictions matched · 0.084 tokens/s**

The reader uses real historical keys and values to propose tokens during generation. Qwen checks each proposal against the entire prefix before releasing any text. At 2M this saved two scans across three prompts. **Interactive generation remains open.**

## Results on an M5 MacBook Air

| Prefix | Peak process RAM | Proposals accepted | Full scans | First prediction | Verified tokens/s | Control tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| [65,536](../runs/dynamic/65536.json) | 3.42 GB | 21/27 | 11/32 | 0.63 s | 6.76 | [2.55](../runs/dynamic/65536-control.json) |
| [130,560](../runs/dynamic/130560.json) | 3.45 GB | 21/28 | 11/32 | 0.97 s | 4.62 | [1.53](../runs/dynamic/130560-control.json) |
| [2,097,152](../runs/dynamic/2097152.json) | 4.22 GB | 2/5 | 10/12 | 21.78 s | 0.084 | [0.073](../runs/dynamic/2097152-control.json) |

- **65K and 130K** · One 32-token code continuation per size. Every greedy token and BF16 logit digest matched the separate stock Qwen runs at [65K](../runs/reader/parity-stock-65536.json) and [130K](../runs/reader/parity-stock-130560.json). Each trial used up to three proposals per round.
- **2M** · Three prompts, four predictions each, one proposal per round. All 12 greedy tokens, hidden-state digests and 1,823,232 BF16 logits matched the [two-head reference](../runs/research/audit-2097152.json). It uses the [checked prefix chain](full_reference.md#dense-extensions-beyond-the-1m-anchor). This extrapolates beyond Qwen’s 131,072 positions. Matching the model says nothing about factual answer quality.
- **Timing** · First prediction starts after loading and checksums. Decode speed includes selection, drafting, verification and corrections after token one. The 2M columns show medians across three prompts. The control disables drafting in the same reader. These are single runs and disk caching and temperature can affect timings.
- **Memory** · macOS lifetime peak process footprint in decimal GB, excluding the OS file cache. The [first 2M run](../runs/dynamic/2097152-resident.json) kept all weights loaded and missed the cap at **5.025 GB**. Keeping 20 decoder layers loaded and staging eight brought peak memory down to **4.22 GB**. Both smaller runs kept all weights loaded.

## Where the time goes

1. Open the lossless archive. The first 2M input IDs re-encode to **1.62 MB** from the existing 4M token file. The separate 2M packed BF16 KV occupies **45.12 GB** on disk. Opening and validating the files took 21.33 s.
2. Stream one KV head at a time. For each of 56 layer/head pairs, score two keys per 32-token page against the live query. Keep 32 high-scoring pages, four initial positions and 128 recent positions for the next draft.
3. Draft with those original KV rows and the committed suffix at its original rotary position. Selection changed on both 2M prompts that made a second draft. The reader replaced 743 and 816 of 1,792 selected pages respectively.
4. Check the proposed inputs in causal order, sharing a single disk scan. Release the matching prefix and the full model’s next prediction. Discard all KV derived from rejected guesses.

At 2M, ten passes read **451.24 GB** of logical KV across 12 predictions, down from **541.49 GB**. That is still **37.60 GB per prediction** on average. The three queries took 169.47 s in total with drafting and 196.67 s without it, excluding setup. The [71.87 tokens/s compact reader](compact_reader.md) uses selected text and has a different accuracy tradeoff.

## Use a saved session

Use the 65K session from the reproduction commands below or an [existing BF16 session](fast_reader.md#try-a-saved-session). Run Python with `PYTHONPATH=experiments`. The default selection needs at least 1,216 archived positions. Leave room within the configured context for the prompt and continuation. This experiment generates a fixed number of tokens.

```python
from dynamic_kv import DynamicReader
from experiment import encode
from kv_rebuild import Session

session = Session(mode="exact").open("results/kv-rebuild/65536-265130/session")
reader = DynamicReader(session.archive, session.net, layers=session.net.layers)
ids = encode(session.tok, "The next line of code is")
batches = []
report = reader.generate(ids, steps=16, on_tokens=batches.append)
print(session.tok.decode([token for batch in batches for token in batch]))
```

## Reproduce

Follow the [MLX setup](method.md#reproduce) and run from the repository root. The [short-context trial](fast_reader.md#can-we-keep-full-attention) builds the stock sessions. Skip that first command if the sessions already exist.

```bash
python experiments/resident_trial.py results/kv-rebuild
for n in 65536 130560; do
  python experiments/dynamic_trial.py "results/kv-rebuild/$n-265130/session" "results/dynamic/$n.json"
done
```

For the [verified 2M cache](full_reference.md#run-a-checked-build-with-one-command), stop the existing builder at 2,097,152. The command reads the completed cache without changing it.

```bash
python experiments/dynamic_trial.py results/checked-4m/cache results/dynamic/2097152.json \
  --packed --draft 1 --resident-layers 20
```

Use `--draft 0` with a separate output filename for the control. To repeat the over-budget 2M trial use `--resident-layers 28`. The [trial](../experiments/dynamic_trial.py) compares model outputs with the saved references before writing a report.

```bash
PYTHONPATH=experiments python -m unittest test_dynamic_kv
CHECK_MODEL=1 PYTHONPATH=experiments python -m unittest test_dynamic_kv.DynamicTests
```

The [tests](../experiments/test_dynamic_kv.py) switch the query to select a different key, overwrite the scratch buffer and check the copied values. The model test forces incorrect drafts and checks that the [reader](../experiments/dynamic_kv.py) releases the same tokens as stock Qwen.

### Longer 2M control

The [32-token reference](../runs/dynamic/reference-2097152.json) uses the same code-completion prompt as the 65K and 130K trials. The [stock two-head decoder](../experiments/decode_reference.py) generates one greedy token per scan over the checked prefix. It stores every token ID and the BF16 hidden-state and logit digests. The 32 positions include end-of-text tokens because this is a fixed-length numerical test. Qwen’s continuation was fragmented and did not implement the requested sort function.

- **3.02 GB** peak process memory · **1,443.97 GB** of logical packed KV reads
- **20.72 s** setup · **12.69 s** to first prediction after setup · **348.37 s** for 32 predictions including the first
- **0.092 tokens/s** for predictions 2–32. This run used four file workers and a macOS cache hint. The three short prompts above use a different file reader.

```bash
python experiments/decode_reference.py results/checked-4m/cache results/dynamic/reference-2097152.json
PYTHONPATH=experiments python -m unittest test_decode_reference
```

### Can one scan verify two alternative guesses?

[Branch verification](../experiments/branch_verify.py) ranks individual keys using the last committed input. For each KV head it copies 4,096 original rows into the draft cache, including the first and latest 64. At 2M it chooses at most one interior row per 16-position interval. Two guesses share one full scan. Each candidate has its own causal suffix. Only the path chosen by the full decoder can affect later tokens.

| Prefix | Exact predictions | Scans | Peak RAM | Generation |
|---|---:|---:|---:|---:|
| [65,536](../runs/dynamic/branch-65536.json) | 32/32 | 17 | 3.67 GB | 4.91 tokens/s |
| [130,560](../runs/dynamic/branch-130560.json) | 32/32 | 17 | 3.74 GB | 2.82 tokens/s |
| [2,097,152](../runs/dynamic/branch-2097152.json) | 32/32 | 23 | 4.21 GB | 0.078 tokens/s |

- All 96 greedy IDs and logit digests matched. All 32 hidden digests also matched at 2M.
- At 2M, the verifier accepted seven first choices and two alternatives. This saved **nine scans** and cut logical KV reads from 45.12 to **32.43 GB per prediction**.
- The run took **419.14 s** versus **348.37 s** for the longer control. Fewer reads did not make this run faster. The readers differ in staging and read-ahead, and disk load varied.

```bash
for n in 65536 130560; do
  python experiments/branch_trial.py "results/kv-rebuild/$n-265130/session" "results/dynamic/branch-$n.json"
done
python experiments/branch_trial.py results/checked-4m/cache results/dynamic/branch-2097152.json --packed --layers 10
CHECK_MODEL=1 PYTHONPATH=experiments python -m unittest test_branch_verify
```
