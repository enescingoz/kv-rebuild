# Can memory follow the right subject through an update?

**Only 1 of 36 new stories passed every test with a date-aware reader.** The strongest quote alone never passed a whole story. Chronology often resolved which report came first, but the reader picked a different subject too often.

| [Blind trial](../runs/research/report-blind.json) | Correct quote and source / 576 | Wrong version | Wrong subject | Right report, imprecise quote | Declined | Full stories / 36 |
|---|---:|---:|---:|---:|---:|---:|
| Strongest span | 216 | 252 | 64 | 36 | 8 | 0 |
| Choose by date | **270** | 2 | 236 | 60 | 8 | 1 |
| Filter by relevance, then date | 256 | 52 | 48 | 44 | 176 | 1 |
| Stricter filter, then date | 224 | 72 | 16 | 32 | 232 | 0 |

## What changed?

- A separate agent wrote [36 original stories](../experiments/fixtures/reports.json) with two reports and two plausible distractions each. We fixed the reader and scoring code before inspecting the answers. This is a small synthetic test of the reader given four messages. It does not measure search over 4M tokens.
- For each wording, [swap the two dates](../experiments/report_pairs.py), reverse message order and ask separately for the first and last report. Two wordings × two date assignments × two orders × two directions gives 16 correlated checks per story. All methods were invariant to presentation order. The caller specifies the direction explicitly.
- The [reader](../experiments/report_reader.py) extracts a quoted phrase from each eligible user report with MiniLM. The two filters score the question and surrounding text with a second MiniLM cross-encoder. The clock uses **report time**. An event described in a report can have an earlier date.
- The ordinary relevance filter got **200/288** with the original wording and **56/288** with a paraphrase. Choosing by date alone got 152 and 118. A stricter filter can hide the most recent update and make an old fact look current.
- Each story has ten additional controls. Only one story passed all **26** with the ordinary filter. It handled **53/72** missing facts, **52/72** simultaneous conflicts, **72/72** explicit withdrawals and **79/144** earlier cutoffs with an assistant echo. The withdrawal wording is fixed. The time rules have no way to tell which subject an ambiguous withdrawal refers to.
- [Peak process footprint](../runs/research/report-blind.time) was **0.29 GB**. All model inference in this experiment ran on the CPU. Scoring checks the exact source ID and [normalized wording](../experiments/memory_qa.py) after freezing all predictions.

## Reproduce

Use the [extractive reader](extractive_memory.md#reproduce) and [MS MARCO cross-encoder](history.md#reproduce-locally) locally. Keep their pinned weights outside the repository.

```bash
mkdir -p results
ranker="$HOME/models/kv-rebuild/rank"
/usr/bin/time -lo results/report-blind.time python experiments/report_pairs.py \
  --reader "$SPAN_MODEL" --ranker "$ranker" --out results/report-blind.json
```
