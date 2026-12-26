# Compact reader on Apple Silicon

Use this mode to look up named records in a large archive. The reader saves all Qwen token IDs and gives the model a small selection for each question. **Archive length and attention length are different.** Use [resident mode](fast_reader.md#can-we-keep-full-attention) for tested BF16 full-attention parity.

## Run it locally

Follow the [MLX setup](method.md#reproduce). From the repo root, convert the base Qwen2.5-1.5B weights once to affine 4-bit MLX weights with group size 64. The output stays in the ignored results directory.

```bash
python experiments/compact_reader.py prepare
printf 'ROUTE_COLOR = "pink"\nPUBLIC_COLOR = ROUTE_COLOR\n' > results/routes.py
python experiments/compact_reader.py build results/routes.py results/routes.qbc
python experiments/compact_reader.py lookup results/routes.qbc PUBLIC_COLOR
python experiments/compact_reader.py ask results/routes.qbc '# The value of PUBLIC_COLOR is "' --steps 4
```

Keep the process open for repeated requests. Set `PYTHONPATH=experiments` before starting Python.

```python
from pathlib import Path
from compact_reader import Reader
from cone import Tape

reader = Reader(Tape(Path("results/routes.qbc").read_bytes()))
print(reader.bindings.lookup("PUBLIC_COLOR"))
print(reader.ask('# The value of PUBLIC_COLOR is "', steps=4))
```

- **Ingestion** · Tokenize a file or source directory and verify every ID after decompression. No transformer prefill over the full archive. Keep the archive private.
- **Retrieval** · Rebuild a token index on open. Each independent request uses the latest 512 tokens, up to 160 retrieved tokens and the prompt. Uppercase assignments can be followed through short alias chains. Ambiguous names and cycles are skipped. This is a text search and cannot resolve Python scopes or imports.
- **Generation** · The 1,280-position cap includes the prompt and generated history. KV allocation is bounded. The archive, decoded IDs and search index grow with the input. A missed record can produce a wrong answer even though its tokens are preserved.

## Measurements

M5 MacBook Air, Qwen2.5-1.5B with the same 4-bit weights throughout. Peak is macOS process footprint including the model and in-memory index. The archive column counts the compressed file alone.

| Archived tokens | Archive | Peak RAM | First token | Tokens/s | Lookups |
|---:|---:|---:|---:|---:|---:|
| [65,536](../runs/compact/compact-65536.json) | 0.057 MB | 1.75 GB | 220 ms | 67.52 | 48/48 |
| [130,560](../runs/compact/compact-130560.json) | 0.123 MB | 1.78 GB | 187 ms | 65.99 | 96/96 |
| [262,144](../runs/compact/compact-262144.json) | 0.232 MB | 1.77 GB | 204 ms | 66.48 | 96/96 |
| [524,288](../runs/compact/compact-524288.json) | 0.499 MB | 1.76 GB | 187 ms | 66.07 | 96/96 |
| [1,048,576](../runs/compact/compact-1048576.json) | 0.951 MB | 1.81 GB | 193 ms | 66.45 | 96/96 |
| [2,097,152](../runs/compact/compact-2097152.json) | 1.616 MB | 1.96 GB | 184 ms | 71.87 | 96/96 |

- **Generation** · Median across three Python prompts with 256 forced steps each. Rates cover steps 2–256. One 524K trial emitted EOS at step 174. Normal generation stops at EOS. These timings measure throughput, not code quality.
- **Attention** · Up to 786 active positions in the timed completions, with 28 MiB allocated for KV. Each new request selects fresh evidence. There is no mid-generation refresh or access to omitted tokens.
- **Lookup** · Insert 16 records at 65K or 32 at longer lengths into Python source. Ask three one-token questions per ID, including one rewording. Sizes above 130K redistribute the same records across the archive. This is a development set with repeated questions.
- **Setup** · First token includes retrieval and prompt processing after the model and archive open. At 2M, packing took 0.31 s and opening the model and archive took 0.93 s. Median one-token lookup took 252 ms. Excludes one-time weight conversion, generating the source fixture and tokenization.

### Same model, same first prompt

| History | Method | Peak RAM | Tokens/s | Correct lookups |
|---:|---|---:|---:|---:|
| 65,536 | [Full attention](../runs/compact/stock-65536.json) | 3.40 GB | 30.62 | 18/48 |
| 65,536 | Compact | 1.75 GB | 67.52 | 48/48 |
| 130,560 | [Full attention](../runs/compact/stock-130560.json) | 5.37 GB | 10.79 | 8/96 |
| 130,560 | Compact | 1.78 GB | 67.66 | 96/96 |

The full-attention reader prefills every token and retains dense BF16 KV. The compact reader changes the model input. No full-attention baseline was run above the configured 131,072 positions for this 4-bit experiment.

### Which constants did the model actually get right?

Separate synthetic trial with six direct constants, six aliases and six absent names per size. Source checks compare all selected lines, including empty results. Qwen must finish the quoted answer within four generated tokens. For absent names it should say "unknown".

| Archive | Source checks | Direct | Alias | Missing |
|---:|---:|---:|---:|---:|
| [65,536](../runs/compact/symbols-65536.json) | 18/18 | 6/6 | 6/6 | 0/6 |
| [130,560](../runs/compact/symbols-130560.json) | 18/18 | 6/6 | 5/6 | 6/6 |
| [262,144](../runs/compact/symbols-262144.json) | 18/18 | 6/6 | 5/6 | 0/6 |
| [524,288](../runs/compact/symbols-524288.json) | 18/18 | 6/6 | 6/6 | 6/6 |
| [1,048,576](../runs/compact/symbols-1048576.json) | 18/18 | 6/6 | 6/6 | 6/6 |
| [2,097,152](../runs/compact/symbols-2097152.json) | 18/18 | 6/6 | 6/6 | 6/6 |

## Reproduce

```bash
python experiments/compact_trial.py --stock --through 2097152
python experiments/compact_symbols.py --through 2097152
PYTHONPATH=experiments CHECK_COMPACT=1 python -m unittest test_compact_reader
```

The [ladder](../experiments/compact_trial.py) runs each size in its own process. Each step checks exact ID recovery, all single-token record answers, peak process footprint under 5 GB and three completions at 10+ tokens/s with first token under two seconds. The [constant test](../experiments/compact_symbols.py) checks source selection separately from answer quality.
