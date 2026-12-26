# Fast lookup at 65K and 130K

**The archive keeps every token. Fast generation sees a selection.** At 130,560 tokens, Qwen answered 96/96 synthetic ID lookups correctly with that selection and a short source excerpt. It also guessed on every missing ID. Use the source line itself when you need a literal record.

For exact stock outputs on our test suite, see [resident full attention](#can-we-keep-full-attention).

## Try a saved session

Follow the [Apple Silicon setup](method.md#reproduce) for Qwen2.5-1.5B BF16. Run from the repository root with the virtual environment active.

```bash
printf 'The color for order XY12345 is blue.\n' > results/example.txt
python experiments/kv_rebuild.py build results/example.txt results/orders
python experiments/kv_rebuild.py ask results/orders 'The color for order XY12345 is' \
  --mode grounded --require XY12345 --field color --steps 1
```

- Build once from a UTF-8 file or small source directory. Keep the session private. It contains the original token IDs and full BF16 KV. Use a new directory for each build.
- Each call starts from the same saved prefix. Leave space for the question and output within 131,072 positions. Grounding uses up to 160 spare positions. This base model completes text.
- The CLI opens the model and verifies all files on every invocation. For repeated queries, keep the session open in Python with `PYTHONPATH=experiments`.

```python
from kv_rebuild import load

session = load(mode="grounded").open("results/orders")
print(session.evidence("XY12345", "color"))  # Exact matching lines
print(session.ask("The color for order XY12345 is", max_tokens=1,
                  require="XY12345", field="color"))
```

The optional guard scans decoded text for whole, case-sensitive literals on one line. It returns `None` on a miss. Synonyms or split records can be rejected. A match alone cannot establish that a generated answer is true.

## Reader measurements

| Prefix | Reader | Peak process | Warm first token | Tokens/s | Open model + session |
|---:|---|---:|---:|---:|---:|
| 65,536 | [Stock](../runs/reader/stock-65536.json) | 5.56 GB | 249 ms | 15.79 | 2.81 s |
| 65,536 | [Grounded](../runs/reader/grounded-65536.json) | 3.75 GB | 168 ms | 27.41 | 2.20 s |
| 130,560 | [Stock](../runs/reader/stock-130560.json) | 7.44 GB | 638 ms | 7.46 | 4.42 s |
| 130,560 | [Grounded](../runs/reader/grounded-130560.json) | 3.83 GB | 235 ms | 19.06 | 3.00 s |

- **Timing** · One forced 256-token code completion per reader after QA and setup. First token includes selection and loading. Rate covers tokens 2–256. The median grounded one-token QA took 89 ms and 159 ms respectively. Optional literal checks are excluded from these timings.
- **Storage** · Both readers use the same dense prefix. KV files take 1.88 GB and 3.74 GB, plus token tapes of 57,363 and 122,588 bytes. Opening checks every file. Stock loads all KV into RAM at setup.
- **Reads** · Grounded loads 234.88 MB of historical KV once per request and reuses it during decoding. That counts logical file reads. macOS attributed zero physical disk reads to either warm completion. Both readers still access RAM every step.
- **Scope** · M5 MacBook Air, decimal units, separate processes, macOS peak process footprint. The OS file cache is outside that measure. Model loading and session opening alone took over two seconds. No build peak or cold-start speed claim. No extrapolation to 2M.

## What changed in the answers?

| Test | 65K stock | 65K grounded | 130K stock | 130K grounded |
|---|---:|---:|---:|---:|
| City, color, reworded lookup with ID | 16/48 | 48/48 | 9/96 | 96/96 |
| Alias given in question | 4/8 | 8/8 | 0/8 | 8/8 |
| Update given in question | 7/8 | 8/8 | 7/8 | 8/8 |
| Say “unknown” for missing ID | 0/8 | 4/8 | 0/8 | 0/8 |
| Choose one of two records by city | 1/8 | 8/8 | 0/8 | 8/8 |
| Hyphen inserted into ID | 1/8 | 8/8 | 0/8 | 8/8 |
| Reverse lookup by color | 2/8 | 6/8 | 0/8 | 8/8 |
| Say “unknown” for missing field | 0/8 | 2/8 | 0/8 | 0/8 |
| Predict next Python token given the true prefix | 58/64 | 57/64 | 32/64 | 29/64 |

- **Task** · Synthetic job records inserted into Python source. Each answer is scored on one greedy token. The first row uses 16 or 32 records and three prompts per record. The reverse and missing-field templates were added after tuning on the earlier questions. They reuse the same records.
- **Literal evidence** · The separate line check returned the expected city and color lines for all 48 records across the two runs and no lines for the missing driver field. That is 48/48 and 96/96 checks, including repeated records. These checks did not supply answers to the model.
- **Divergence** · Grounded matched stock on 63/64 and 43/64 teacher-forced code predictions. Free generation diverged after 28 and 9 tokens. Zero of 80 and 128 QA logit digests matched. Faster lookup can change the answer.
- **Extra trials** · [65K stock](../runs/reader/stress-stock-65536.json) · [65K grounded](../runs/reader/stress-grounded-65536.json) · [130K stock](../runs/reader/stress-stock-130560.json) · [130K grounded](../runs/reader/stress-grounded-130560.json)

## How it works

- **exact** (default) streams every layer from disk for each prediction. **stock** keeps the full KV in memory.
- **verified** proposes up to four tokens copied from a matching suffix. Each round checks them sequentially against full attention, rolling back at the first mismatch. Two six-token prompts per length matched serial greedy decoding on 24/24 IDs. The copied excerpt needed two scans instead of six. The fresh code prompt needed all six.
- **adaptive** ranks 512-token pages by rare token sequences, keeping the first and most recent pages plus matching neighborhoods. Four workers load up to 8,192 positions with their original rotary positions. **grounded** also prepends matching source lines, ranking competing identifiers by shared words. Both are approximate. The index and disk space grow with the prefix.
- **q8** and **q4** are experimental in-memory KV quantization baselines. No mode retrains the model.

## Reproduce

```bash
python experiments/kv_rebuild.py benchmark --ladder --modes grounded --stress
PYTHONPATH=experiments CHECK_MODEL=1 CHECK_READER_ROOT=results/kv-rebuild \
  python -m unittest test_kv_rebuild
```

The [benchmark](../experiments/kv_benchmark.py) runs stock and grounded separately. It builds missing sessions under `results/kv-rebuild`. Allow about 5.63 GB for both caches plus at least 2 GB free reserve. Use `--context 65536` in place of `--ladder` for the first size only.

The ladder requires all original lookups, no previously correct core or control answer lost, all 16 literal presence checks, under 5 GB peak, under 2 s warm first token, at least 10 tokens/s and under 500 MB of logical KV file reads per completion. Stress and code quality are reported separately. A pass does not establish general recall.

We reused previously built prefixes for the saved trials. The input hashes, all 56 key/value hashes per size and all 144 original stock logit hashes matched the earlier reference. Fresh runs build from source and report build cost separately. The [tests](../experiments/test_kv_rebuild.py) check saved reports, corrupted inputs, draft rollback and optional live parity.

## Can we keep full attention?

**Resident mode** keeps the full prefix in RAM in a lossless format. It expands K and V on the GPU immediately before each layer uses them. There is no page selection, prompt rewriting or retraining.

| Prefix | Reader | Peak process | Warm first token | Tokens/s | Prefix KV in RAM |
|---:|---|---:|---:|---:|---:|
| 65,536 | [Stock](../runs/reader/parity-stock-65536.json) | 5.56 GB | 246 ms | 18.43 | 1.88 GB |
| 65,536 | [Resident](../runs/reader/parity-resident-65536.json) | 4.91 GB | 226 ms | 11.42 | 1.42 GB |
| 130,560 | [Stock](../runs/reader/parity-stock-130560.json) | 7.55 GB | 450 ms | 8.43 | 3.74 GB |
| 130,560 | [Resident](../runs/reader/parity-resident-130560.json) | 6.72 GB | 416 ms | 5.26 | 2.82 GB |

**65K passed the 5 GB and 10 tokens/s targets in this run.** Earlier development runs fell below 10 tokens/s. At 130K, the model and compressed prefix alone take 5.91 GB. This method misses both targets there.

- **Agreement** · For each prefix, compare one forced 256-token greedy completion and every one-token question with a separate MLX-LM stock reader. Compare the chosen ID and a SHA-256 digest of all 151,936 BF16 logits at each position. **336/336** positions matched at 65K and **384/384** at 130K.
- **Answer quality** · This preserves stock mistakes too. Stock answered 16/48 and 9/96 synthetic lookups correctly. The grounded reader above achieves higher lookup accuracy by changing the input and attention.
- **Speed** · First token starts after model loading, prefix validation and fixture setup. The timer includes hashing each prediction. The rate covers tokens 2–256. The paired runs use the same saved dense prefix and run in separate processes. One completion per size measures feasibility. Throughput varies with load.
- **Memory** · Peak macOS process footprint includes the model. Both readers make zero additional logical KV file reads after opening. Each step still processes the entire prefix in RAM. The packed data grows linearly with context length.
- **Storage** · Keep the original BF16 files and an additional packed copy, about 3.30 GB together at 65K or 6.57 GB at 130K. Opening reads both. Model load plus opening took 3.20 s and 4.84 s for the resident reader. The test reuses built prefixes and excludes prefill and packing.

[Metal implementation](../experiments/resident_kv.py) · [Paired trial](../experiments/resident_trial.py) · [Checks](../experiments/test_resident_kv.py)

Each BF16 word keeps its sign and seven mantissa bits. Four bits encode a common exponent or point to a table of exceptions. A Metal kernel reconstructs the original words and appends the live suffix. Opening checks all 56 expanded tensors against the dense archive hashes. Tests exercise all 65,536 BF16 bit patterns.

Run from the [same MLX environment](method.md#reproduce). The first command builds missing sessions, packs them, then checks 65K before 130K. A parity mismatch stops the run. RAM and speed targets are reported separately. Allow at least 12 GB of free disk for both fixtures and the reserve.

```bash
python experiments/resident_trial.py results/kv-rebuild
PYTHONPATH=experiments CHECK_MODEL=1 python -m unittest test_resident_kv
```

To use an existing session, pack it once, then open with `load(mode="resident")` or use the CLI.

```bash
python experiments/kv_rebuild.py pack results/orders
python experiments/kv_rebuild.py ask results/orders 'The color for order XY12345 is' \
  --mode resident --steps 1
```
