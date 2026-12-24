# Can a reader keep an accurate count?

**The first ledger answered 9 of 16 answerable synthetic questions. It declined all 98 LongMemEval questions.** Its small grammar misses most real requests. This experiment stays separate from the default reader.

| [First blind trial](../runs/research/amount-blind.json) | Correct numbers / 16 | Correct refusals / 8 | Wrong attempts |
|---|---:|---:|---:|
| Last extracted number | 9 | 5 | 4 |
| Sum of all extracted numbers | 4 | 5 | 9 |
| Dated ledger | 9 | 6 | 3 |

- A separate research agent wrote [24 original cases](../experiments/fixtures/amounts.json) before the reader was evaluated. We froze the inputs and code before scoring. The [CPU process](../runs/research/amount-blind.time) peaked at 0.39 GB.
- The [trial](../experiments/amount_trial.py) round-trips 4,194,304 Qwen token IDs. It spaces the cases across one tape with repeated padding, one private history per owner. Each query has trusted role, date, message and owner metadata. It scans the owner's eligible messages, then reopens each contributing date and quote by token offsets. This tests scoped arithmetic and citation recovery. The filler is easy to compress and there is no search through 4M distractor tokens.
- The [ledger](../experiments/amount_memory.py) distinguishes an inventory snapshot from a completed action. All three methods share the same extracted candidates. The ledger guessed when a purchase amount was missing, counted a summary twice and missed a retraction.
- On the pinned [LongMemEval-S](reader_trial.md) data we selected every question containing “how many” except immediate day, week, month and year units. All 90 answerable questions went unanswered, as did 8 with missing facts. The grammar rejected 91 questions, six lacked a baseline and one was ambiguous. No gold label enters extraction. Exact matching uses the repository's local word and number metric.

## Reproduce

Use the dataset from the [reader setup](reader_trial.md) and a fresh output path. The JSON includes file digests, synthetic predictions and token offsets, and aggregate benchmark scores. No LongMemEval text is exported.

```bash
/usr/bin/time -l python experiments/amount_trial.py --data "$data" --out results/amounts.json
```

## What changed on fresh questions?

The first run is reproducible at commit `a414262`. We then added explicit place filters, more verb forms, dated duplicate detection, missing values, retractions and running totals. We froze the next version before opening the [32 new cases](../experiments/fixtures/amount-holdout.json).

| [Revised trial](../runs/research/amount-revised.json) | Correct numbers | Correct refusals | Wrong attempts | Overall |
|---|---:|---:|---:|---:|
| Ledger, original development set | 16/16 | 8/8 | 0 | 24/24 |
| Last number, fresh set | 5/21 | 7/11 | 15 | 12/32 |
| Sum, fresh set | 6/21 | 7/11 | 14 | 13/32 |
| **Ledger, fresh set** | **12/21** | **10/11** | **1** | **22/32** |
| Ledger, LongMemEval-S subset | 0/90 | 8/8 | 0 | 8/98 |

- The [process](../runs/research/amount-revised.time) took 8.69 seconds including both 4M tapes, two dataset passes and token verification. Peak footprint was 0.39 GB.
- On the fresh set we declined nine answerable questions. The one wrong answer added two reports of skating classes even though the next sentence said they might overlap. The reader failed to carry that uncertainty across the sentence boundary.
- On the benchmark the parser rejected 86 questions. The remaining 12 lacked a clear baseline, matching events or an unambiguous value. The result rules out using this ledger alone for general questions.
