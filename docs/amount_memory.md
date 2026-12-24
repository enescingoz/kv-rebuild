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

### After reviewing the misses

The blind score above is from commit `110cb30`. We added an uncertainty check across sentences. On the [development rerun](../runs/research/amount-overlap.json), the reader declined the overlapping reports. That made **23/32** correct with zero incorrect attempts. It still missed nine answerable cases, and the LongMemEval result did not change. [Process log](../runs/research/amount-overlap.time).

## Is the right number in the retrieved evidence?

We ran a [separate CPU audit](../experiments/number_evidence.py) on the same 98 questions using the [time-restricted reader inputs](time_memory.md). We selected up to ten explicit numbers and ten user excerpts by topic. Each number points to an exact character range in a dated message. The reader can read a value, add values or subtract two values from distinct turns.

| [Evidence retained](../runs/research/number-audit.json) | Answerable questions with marked turns from every required session |
|---|---:|
| Original top-five session excerpts | 70/90 |
| Number pointers alone | 39/90 |
| Topic-ranked user excerpts alone | 58/90 |
| Both together | 59/90 |

- **Answers.** A simple rule accepted a single consistent number near the nouns in the question. It matched 9 of 19 attempted answerable questions. Only six matched both the answer and all required marked sources. It guessed once on the eight unanswerable questions. We keep this heuristic out of the general reader.
- **Diagnostic only.** Of 62 questions with a single integer as the reference answer, 28 had the number in the table. Trying every two-turn sum and absolute difference raised that to 37, versus 13.54 on average after rotating the answers. Only **11/62** had a matching candidate whose operands covered marked turns from every required session. Looking for a known answer in a set cannot show that a reader chose the correct calculation.
- **Cost.** Both lists together kept 247,897 of 671,146 excerpt characters over the 90 answerable questions. We lost complete marked evidence for 11 more questions. The [audit](../runs/research/number-audit.time) excludes initial retrieval. Keeping the original messages matters when the answer depends on counting events.

After [preparing the private input pack](time_memory.md), run the following command. The scorer consults annotations only after building the candidate lists and the direct predictions.

```bash
python experiments/number_evidence.py --data data/longmemeval_s.json \
  --pack results/strict.reader-pack.json --manifest results/strict-pack.json \
  --out results/number-audit.json
```
