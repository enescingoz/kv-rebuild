# Calculating elapsed time from retrieved conversations

**Does date arithmetic help once search has found the evidence?** We tested a small [calendar tool](../experiments/elapsed_time.py) with the same top five sessions as the [Qwen3-4B reader](reader_trial.md). It can run on a CPU without model weights. It answers only when it can ground one or two dates in user statements.

## What changed?

- Search, prompt data and the fallback reader stayed fixed. The tool recognizes questions beginning with “How many days”, “How many weeks” or “How many months”.
- Dates such as “yesterday” refer to the timestamp of the retrieved message. “Ago” in the question refers to the date the question was asked. Each selected event includes the session header and a character range in the supplied excerpt.
- The tool looks for distinct event descriptions, declines ambiguous matches and avoids rounding partial weeks or months. If it declines, we use the original model answer. Lexical matching can still pair the wrong event with a date.
- We split the questions by hashing the text with a fixed prefix. Of 65 questions matching the opening phrase, 24 were available during development and 41 were set aside for this rule. The original reader had already been evaluated on the full benchmark.

## Exact text comparison

| Same 500 questions | Reader | Reader with calendar |
|---|---:|---:|
| 470 answerable | 141 | 142 |
| 30 with no answer, correctly declined | 14 | 14 |
| 24 development time questions | 1 | 2 |
| 38 answerable time questions set aside | 1 | 1 |

The [paired experiment](../runs/research/elapsed-trial.json) changed 19 answers, gaining two exact matches and losing one. On the questions set aside, it gained one and lost one. The tool took 28 ms to process all 500 preselected inputs. The [whole process](../runs/research/elapsed-trial.time) also loads the source dataset for scoring. It reuses existing predictions and excludes search and model runtime.

## Did it get the duration right?

**18/19 correct on questions routed to the tool.** The model alone had 4/19 on these same questions. The tool answered only 19 of 65 time questions, so the paired totals include the original reader for the other 46.

| Same [quantity check](../experiments/duration_score.py) for both | Qwen3-4B | With calendar | Gained / lost |
|---|---:|---:|---:|
| Development, 24 answerable | 3 | 10 | +7 / 0 |
| Set aside, 38 answerable | 7 | 14 | +7 / 0 |
| All 62 answerable | 10 | **24** | +14 / 0 |
| Correct refusals, 3 unanswerable | 2 | 2 | 0 / 0 |

- **Why a second score?** 34 references explicitly allow a second value if the last day counts. A short correct answer cannot match that entire explanation. We added this diagnostic after seeing the exact-text results. It is a development measure, separate from official LongMemEval scoring.
- **What counts?** One nonnegative integer in the requested units. The scorer accepts a bare number or the requested unit and an optional “ago”. It accepts an alternative only when the label explicitly permits the following day. It recognized 57 of the 62 answerable labels. Both methods count the five unsupported labels as misses.
- **What did we rerun?** The [second trial](../runs/research/duration-trial.json) regenerated every reader answer on the 65 questions and checked each original prompt length and text score. The tool used the same evidence and produced the same 19 routing decisions. The run [peaked at 3.81 GB](../runs/research/duration-trial.time). No private answers or excerpts are in the reports.
- **What remains?** Even under this rule, the combined reader missed 38 of 62. This experiment covers date differences. It gives no new evidence about general reasoning or retrieval without a history boundary.

## Repeat locally

Start with the same [private evidence pack and reader](reader_trial.md#repeat-locally). These scripts never send conversation data to a judge. Published reports contain row numbers, offsets and metrics.

```bash
python experiments/elapsed_trial.py --pack "$pack" --data "$data" \
  --baseline runs/research/reader-4b.json --out results/elapsed-trial.json
python experiments/duration_trial.py --pack "$pack" --data "$data" \
  --reader "$reader" --baseline runs/research/reader-4b.json --out results/duration-trial.json
```
