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

## Does matching subjects before comparing dates help?

**The best method improved quote selection but failed most missing-fact tests.** We retested the original stories and froze all four variations before inspecting a [second set of 36](../experiments/fixtures/reports2.json). Each competing subject now has its own pair of reports.

| [Original set, repeat](../runs/research/topic-blind.json) and [fresh set](../runs/research/topic-second.json) | Repeat correct / 576 | Fresh correct / 576 | Fresh missing declined / 72 | Fresh wrong subject / 576 |
|---|---:|---:|---:|---:|
| Single highest relevance | 212 | 192 | 21 | 32 |
| Choose by date among nearby matches | **314** | **296** | 19 | 76 |
| Reward another similar message | 290 | 212 | 19 | 208 |
| Require stronger support | 296 | 204 | **50** | 128 |

- [BGE-small and word overlap](../experiments/topic_reports.py) score the question against each statement. We still use MiniLM to extract the answer. The nearby rule keeps reports within 0.065 of the best score. It chooses by date before checking the chosen span. Other rules use an additional similarity score between reports.
- In the fresh set, the nearby rule got **176/288** original phrasings and **120/288** paraphrases. One story passed all 16 positive cases. Zero passed all 26 checks. Choosing the nearest topic can still give a confident answer when the requested subject is absent.
- The [repeat](../runs/research/topic-blind.time) and [fresh](../runs/research/topic-second.time) CPU processes peaked at 0.26 GB each. Embeddings and quote offsets are cached by exact input within each story. Timings include reuse across counterfactuals. They do not represent 576 independent cold calls.
- The [test harness](../experiments/report_pairs.py) now accepts optional reader and scoring functions. The first blind report records the original harness from commit `ebc9145` before that refactor.

Use [BGE-small](history.md#reproduce-locally) and the same extractive reader.

```bash
encoder="$HOME/models/kv-rebuild/dense"
python experiments/topic_reports.py --encoder "$encoder" --reader "$SPAN_MODEL" \
  --out results/topic-blind.json
python experiments/topic_reports.py --encoder "$encoder" --reader "$SPAN_MODEL" \
  --fixtures experiments/fixtures/reports2.json --out results/topic-second.json
```

## Do dates help on actual conversation histories?

**More update questions matched, but overall performance fell.** [This separate trial](../experiments/report_real.py) used the original cross-encoder filters on 500 [time-restricted LongMemEval-S questions](time_memory.md). We applied each rule to the same user excerpts without knowing the benchmark category. The reader did not see the expected answers.

| [Rule](../runs/research/report-real.json) | Exact updates / 71 | Exact overall / 429 | Exact with all required marked sources / 429 | Correct refusals / 30 | Answered despite unavailable future evidence / 41 |
|---|---:|---:|---:|---:|---:|
| Strongest span | 23 | **66** | **38** | 20 | 16 |
| Choose by date | **28** | 48 | 20 | 23 | 7 |
| Filter by relevance, then date | **28** | 56 | 27 | 24 | 2 |
| Stricter filter, then date | 27 | 52 | 25 | **27** | 0 |

- **Scope** · 429 questions had all required sessions available by the cutoff. Of the remainder, 30 were unanswerable and 41 required later sessions. No method cited a future message. The final column counts attempted answers when evidence was unavailable.
- **Limits** · The reader searches up to ten user excerpts from five sessions and returns one quote. It is poorly suited to questions about assistant replies, multiple events or calculations. For example, the strongest span got just 2 of 121 multi-session answers. Literal matching misses valid paraphrases. The [official evaluation](https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/evaluate_qa.py) uses a model judge.
- **Cost** · [0.58 GB process peak](../runs/research/report-real.time) and median 1.53 s for scoring and choosing across four methods on a shared CPU, excluding the earlier input packing step. Timing varied as other experiments ran.

Use the [restricted input pack](time_memory.md#reproduce) and the pinned models above.

```bash
python experiments/report_real.py --reader "$SPAN_MODEL" --ranker "$ranker" \
  --pack results/strict.reader-pack.json --manifest results/strict-pack.json \
  --data data/longmemeval_s.json --out results/report-real.json
```

## Can Qwen quote the right statement?

**Three of 36 stories passed all 26 checks.** On the same second set, [Qwen3-4B](../experiments/quoted_reports.py) received one question and one statement per call. We kept a reply only if it appeared verbatim with unique character offsets. Each statement had a trusted timestamp. We reused identical requests when changing the dates or presentation order.

| [Scoring on 36 stories](../runs/research/quoted-gpu-second.json) | Correct quote and source / 576 | Wrong version | Wrong subject | Correct report, imprecise quote | Declined | Passed all 26 / 36 |
|---|---:|---:|---:|---:|---:|---:|
| Choose by presentation order | 154 | 198 | 148 | 44 | 32 | 0 |
| Choose by report time | **300** | 14 | 148 | 82 | 32 | **3** |

- **Ambiguity** · The dated reader declined 35/72 missing questions, 45/72 simultaneous conflicts and 72/72 fixed withdrawals. It got 104/144 earlier cutoff answers. A refusal here includes an unlocatable generated answer. This is a system decision, not necessarily the model recognizing an absence.
- **Cost** · The [process](../runs/research/quoted-gpu-second.time) peaked at 3.01 GB. Median generation took 2.89 s per unique question and statement pair with weights loaded, across 288 calls on a shared GPU. The data had already been used to test BGE, so these are development results.
- **Boundary** · The exact-span check can detect invented wording. It cannot tell which of two similarly named subjects the user meant. These short stories test quote selection and versioning separately from context retrieval.

Use the [same 4-bit Qwen3 reader](reader_trial.md#repeat-locally). Keep the progress file with raw text outside the tracked results.

```bash
reader="$HOME/models/kv-rebuild/Qwen3-4B-Instruct-2507-4bit"
python experiments/quoted_reports.py --fixtures experiments/fixtures/reports2.json \
  --model "$reader" --out results/quoted-gpu-second.json
```

## Does a second model reject a quote about the wrong subject?

**Strong filtering helped on the original wording and hurt on paraphrases.** We chose a margin above 2 on these development stories for a separate test. Only 4/36 stories passed all 26 checks.

| [Rule before comparing dates](../runs/research/filter-second.json) | Original / 288 | Reworded / 288 | Wrong subject / 576 | Wrong version / 576 | Declined / 576 | Missing declined / 72 |
|---|---:|---:|---:|---:|---:|---:|
| No filter | 154 | **146** | 148 | 14 | 32 | 35 |
| Above 0 | 158 | 140 | 116 | 16 | 72 | 43 |
| Above 2 | **184** | 136 | **72** | 24 | 88 | **51** |
| Decline an uncertain update | 154 | 136 | 108 | **10** | 96 | 45 |

- **Check** · [Qwen3-Reranker-0.6B](role_search.md) sees the question, statement and proposed quote. The score is the logit for yes minus the logit for no. The [verifier](../experiments/quote_filter.py) reconstructs the original answers before checking 190 distinct quotes. No reference answer goes into either prompt.
- **Tradeoff** · Removing a weak update can make an older answer appear current. The last rule discards margins at or below −2. It declines if the remaining first or last candidate scores at or below zero. The stronger threshold improved total correct answers from 300 to 320 while losing nine earlier-cutoff answers.
- **Repeat** · Two runs produced identical score and answer fingerprints. The [second run](../runs/research/filter-second.time) peaked at 2.05 GB in a separate process after quote generation. Requests share results across dates and wordings when inputs are identical.

Use the [ranker setup](role_search.md) and keep the private progress file beside the previous JSON result.

```bash
python experiments/quote_filter.py --fixtures experiments/fixtures/reports2.json \
  --ranker "$HOME/models/kv-rebuild/reranker" --baseline results/quoted-gpu-second.json \
  --out results/filter-second.json
```

## Does the threshold transfer to fresh stories?

**It improved quote selection by 40 answers, but only four stories passed all checks.** A separate agent provided [36 new stories](../experiments/fixtures/reports3.json). Before seeing the questions we chose the margin above 2 and recorded the code fingerprints. The [reader](../runs/research/quoted-gpu-third.json) produced 224 checkable quotes from 288 calls.

| [Result](../runs/research/filter-third.json) | Exact / 576 | Wrong subject | Wrong version | Missing declined / 72 | Earlier cutoff correct / 144 | All checks / 36 |
|---|---:|---:|---:|---:|---:|---:|
| Unfiltered | 266 | 212 | **14** | 22 | **104** | 3 |
| Margin above 2 | **306** | **136** | 30 | **39** | 98 | **4** |

- Correct answers rose from 144 to 166 in the original wording and from 122 to 140 after rewording. Each count is out of 288 correlated trials. Stale answers more than doubled. The rule remains experimental.
- Peak footprints were [3.02 GB for generation](../runs/research/quoted-gpu-third.time) and [2.06 GB for verification](../runs/research/filter-third.time) in separate processes. Repeat the two commands above with `reports3.json` and replace `second` with `third` in each result path.

## How does the quote reader handle the original stories?

On the [first set of 36 stories](../experiments/fixtures/reports.json), choosing by report time improved the number of correct answers from **134 to 282**. It still chose the wrong subject 184 times. No story passed all 26 checks.

| [Qwen3 quote selection](../runs/research/quoted-gpu-blind.json) | Original / 288 | Reworded / 288 | Wrong version / 576 | Wrong subject / 576 | Missing declined / 72 |
|---|---:|---:|---:|---:|---:|
| Presentation order | 76 | 58 | 170 | 212 | 20 |
| Report time | 172 | 110 | 8 | 184 | 20 |

- The date rule made the decision invariant to presentation order in all 288 pairs. Another 78 replies picked the right message but missed the exact quote and 24 declined.
- This is a repeat on known stories. The [GPU process](../runs/research/quoted-gpu-blind.time) peaked at 3.00 GB and took 73.55 seconds. The reader reused 288 distinct model calls across the checks.
- Repeat the `quoted_reports.py` command above with `reports.json` and `--out results/quoted-gpu-blind.json`.
