# What did the reader know at the time?

**Six correct decisions on a synthetic 4M archive.** Two facts, three cutoffs, one local Qwen3-4B-Instruct reader. The archive stores token IDs. A CPU search supplies five sessions to the reader.

| Question | Before the first record | At the first record | After the update |
|---|---|---|---|
| What color is the Cedar team badge now? | Unknown | Amber | Violet |
| Which city hosts the Juniper workshop now? | Unknown | Lisbon | Kyoto |

- **Evidence** · The [live run](../runs/research/time-stream.json) recovered all 4,194,304 input IDs, declined both missing facts and cited the correct session on all four answers. The four records started at offsets 3,944, 1,125,699, 2,262,362 and 3,399,030.
- **Cost** · [3.49 GB peak process footprint](../runs/research/time-stream.time). Median **3.49 s** for ranking and answering with the model loaded. This includes rebuilding a lexical index for each cutoff. Preparing the synthetic archive took 5.56 s.
- **Scope** · [30,152 complete sessions](../experiments/time_stream.py) with repetitive background text. The last 128 tokens were stored but formed an incomplete record and were excluded from search. The 440,615-byte tape alone cannot reproduce the search without trusted session metadata and the message text used for indexing.
- **Limits** · The correct record ranked first on all four answerable questions. This test uses distinctive names and explicit changes. It cannot establish general memory or 4M full attention.

## Could the reader just pick the first result?

[Swap only the timestamps](../experiments/time_swap.py) of two equally worded statements. Keep the question, session IDs, contents, retrieval order and presentation order fixed within each pair. Repeat in reverse presentation order.

| Separate five-session control | Result |
|---|---:|
| Answer changed correctly on both sides of the swap | **4/4 pairs** |
| Correct answer including a citation to the latest session | **8/8** |
| Cited both old and new sessions | 3/8 |

The [predictions](../runs/research/time-swap.json) are from the cited reader alone on two questions. The [process peak](../runs/research/time-swap.time) was 3.09 GB. Neither a fixed session number nor fixed prompt order solves both sides.

## What changed on real benchmark histories?

We treated the question timestamp as an inclusive cutoff to the minute. This is an additional control for LongMemEval-S. The original benchmark provides whole histories. In 76 of 500 histories, 1,475 sessions were dated later on the same day. In **41 of 470** answerable items the dataset required at least one of those sessions. An application with a strict cutoff cannot retrieve that evidence at question time.

| [Paired CPU retrieval](../runs/research/time-paired.json) | All required sessions in top 5 | In top 10 |
|---|---:|---:|
| All dates, all 470 | 415 | 439 |
| Remove later hits after ranking, no backfill | 378 | 400 |
| Exclude later sessions before indexing | 378 | 400 |
| Before and after, only 429 with available evidence | 378/429 | 400/429 |

- The [restricted search](../experiments/time_scope.py) reduced later-dated hits from **161 to 0** across the CPU top-five lists. It preserved exactly the same successes at both limits on the eligible 429 questions. It can return fewer than five sessions. Six histories had fewer than five eligible records, including one empty history.
- The earlier neural search returned **164** later-dated hits in **57** questions. This shows exposure to those messages. The effect on individual answers is unknown. The [paired audit](../runs/research/time-paired.time) measured retrieval separately from answer generation.
- **Live use** · Pass `hits=None` to [reader_choices.answer](../experiments/reader_choices.py) for a new search restricted to one authorized history. With fewer than five eligible sessions it returns `insufficient_history`. If supplying hits, select them using only eligible data. Trusted dates and turns must correspond to the token ranges. Supply dates in a common time zone.

## Can future messages influence the restricted prompts?

**0 of 500 inputs changed** when we replaced the contents of every later session with ten copies of the question. This checks retrieval and prompt construction. The [paired reader trial](#did-the-reader-use-later-messages) checks the resulting answers.

| [Preparation](../runs/research/strict-pack.json) and [decoy check](../runs/research/strict-check.json) | Count |
|---|---:|
| Later sessions replaced across 76 histories | 1,475 |
| Excerpts in the 494 restricted prompts | 15,153 |
| Histories with fewer than five eligible sessions | 6 |
| Prompts that change if we allow all dates | 59 |
| Of those, prompts available only with all dates | 6 |
| Reordered hits with identical messages and source turns | 2 |

- [Prepare](../experiments/time_pack.py) one local tape per question from the top five sessions. The 6,899,309 token IDs are the sum across these tapes. [Preparation time and memory](../runs/research/strict-pack.time).
- [Rebuild](../experiments/time_check.py) the tapes with decoys. Check every ID, message, source turn, selected span, rank and tape digest against the original. Then restore the original messages and run the same search with all dates. The question timestamp remains fixed. [Check time and memory](../runs/research/strict-check.time).
- [Read](../experiments/time_trial.py) the 494 restricted prompts, then the 59 changed all-date prompts. Reuse a reply only if the chat, session IDs, source turns and excerpts match. A rank change can move a verified token span on the second tape. The comparison includes effects on ranking and availability.
- Use Qwen3-4B-Instruct with citations and one formatting retry. Keep the existing 80-token limit. The first attempt can accept a clipped answer that parses. This trial omits the short-answer filter. Earlier results used different retrieval and cannot isolate the cutoff effect.
- Score after both passes. Count **429** with available evidence, **41** requiring at least one later session and **30** official missing answers separately. Track required sessions, excerpts from marked turns, citations and normalized exact answers. A marked turn can contain several facts. Citing a fragment alone does not prove the answer. Missing history, malformed outputs and explicit refusals are distinct.

## Did the reader use later messages?

**Zero replies cited future messages with the cutoff in place.** In the [paired run](../runs/research/strict-reader.json), removing the cutoff let 39 replies cite later messages. We ran the 500 restricted cases first, then reran the 59 changed inputs with all dates allowed.

| Same 500 LongMemEval-S questions | All dates | Through the question time |
|---|---:|---:|
| Retrieved every required session, evidence available | 378/429 | 378/429 |
| Showed a marked turn in each required session | 360/429 | 360/429 |
| Cited a marked turn in each required session | 205/429 | 203/429 |
| Normalized exact answer | 141/429 | 140/429 |
| Exact answer with marked citations | 93/429 | 91/429 |
| Attempted when required evidence came later | 40/41 | 19/41 |
| Explicitly declined when the benchmark had no answer | 6/30 | 6/30 |
| Replies citing at least one later message | 39/500 | **0/500** |

- **Where it fails** · The restricted reader answered 383 of 429 eligible questions. Of the 30 missing cases, it guessed 17 times and produced seven invalid replies. Filtering out future sessions prevents that source of leakage. The reader still needs to recognize when evidence is insufficient.
- **Separate group** · Of 41 questions requiring later sessions, eight restricted answers matched the reference words. None could cite every required session. We exclude all 41 from the 429 eligible questions.
- **Cost** · The 4-bit Qwen3-4B reader used 553 prompts and 90 retries. Median reader time was 10.54 s. The highest measured process footprint was 4.03 GB over [two](../runs/research/strict-reader-first.time) [interruptions](../runs/research/strict-reader-second.time) and the [completed run](../runs/research/strict-reader.time). This shared Mac slept during the run. The timing includes GPU contention and excludes separate retrieval and archive preparation.

## Do alternative answers help?

We replayed the [existing short and cited predictions](cited_reader.md#can-the-same-reader-catch-missing-facts). The two prompts use the same frozen reader. An explicit short-answer refusal stops all four policies. The other choices use only reply status, retry status and optionally excerpt relevance.

| [500-question replay](../runs/research/reader-choices.json) | Exact / 470 | Exact with marked sources | Guesses / 30 missing | Withheld / 30 missing |
|---|---:|---:|---:|---:|
| Check short answer first | 148 | 90 | 14 | 0 |
| Also offer uncited fallback | **151** | 90 | 14 | 0 |
| Fallback and withhold every retry answer | 147 | 86 | 9 | 5 |
| Fallback and check retry relevance | 150 | 89 | 10 | 4 |

- A fallback is allowed only when the cited prompt voluntarily says Unknown on its first attempt. Eight short answers were surfaced without citations. Three matched the reference. Their source support remains unverified.
- The optional MiniLM check requires a positive raw relevance score on at least one cited excerpt after a formatting retry. Only 13 attempted answers reached this decision. Relevance alone cannot verify the answer. Withholding a reply is counted separately from a correct refusal. All four policies explicitly declined 15 missing facts and failed formatting once on missing facts.
- Dropping questions with later-dated excerpts left 420 answerable and 23 missing. The first policy scored 133 exact with 11 guesses, the relevance check 134 with 8 guesses. The original retrieval still used full histories. This subset cannot establish the effect of rerunning the reader with time-restricted search.
- These policies were explored on the same results. The replay uses saved text scores and citation coverage. It does not measure a fresh inference run or use the official benchmark judge.

## Who performed the action?

The [calendar reader](../experiments/turn_calendar.py) now checks who performed an action before comparing competing dates. It keeps pronouns on both sides of a two-event question and checks whether the subject, topic and date belong together.

| Check | Earlier reader | Revised reader |
|---|---:|---:|
| [36 synthetic cases](../experiments/fixtures/calendar_actors.json) | 21 correct | 36 correct after development |
| Calendar answers with a correct quantity and marked evidence | [13/14 attempts](../runs/research/turn-calendar.json) | [10/11 attempts](../runs/research/turn-bound.json) |
| Same 62 answerable time questions, using earlier reader on deferral | 21 correct | 19 correct |

A separate agent wrote the synthetic cases before seeing the fix. The first revision got 35/36. After inspecting a missed case we split clauses more carefully, so 36/36 is a regression result. All 16 quotes reopened in the [revised run](../runs/research/turn-bound.time). The stricter English rules reduced coverage on the broader test. They can still misread indirect speech and complex sentences.

## Reproduce

Use [the model and dataset setup](reader_trial.md#repeat-locally). The first two experiments generate local synthetic records. They need no external dataset. Keep private packs and progress files out of Git.

```bash
mkdir -p results
reader="$HOME/models/kv-rebuild/Qwen3-4B-Instruct-2507-4bit"
python experiments/time_stream.py --reader "$reader" --out results/time-stream.json
python experiments/time_swap.py --reader "$reader" --out results/time-swap.json

python experiments/time_scope.py --data data/longmemeval_s.json \
  --rankings runs/overnight/public-qa.json --out results/time-paired.json
python experiments/reader_choices.py --out results/reader-choices.json
PYTHONPATH=experiments python -m unittest test_reader_choices test_time_trial
```

Run the paired experiment in order. Use a new output directory for a different model or code revision. An interrupted reader resumes from its private checkpoint every five cases.

```bash
reader="$HOME/models/kv-rebuild/Qwen3-4B-Instruct-2507-4bit"
mkdir -p results
inputs=(--data data/longmemeval_s.json --pack results/strict.reader-pack.json)
checks=(--manifest results/strict-pack.json --controls results/all-dates.reader-pack.json)
python experiments/time_pack.py "${inputs[@]}" --out results/strict-pack.json
python experiments/time_check.py "${inputs[@]}" "${checks[@]}" --out results/strict-check.json
/usr/bin/time -lo results/strict-reader.time python experiments/time_trial.py "${inputs[@]}" "${checks[@]}" --audit results/strict-check.json \
  --reader "$reader" --out results/strict-reader.json
```

For the fourth replay policy, add `--pack results/citations.reader-pack.json --progress results/message-neural.progress` from the [MiniLM experiment](cited_reader.md). Use the matching original inputs. The [calendar commands](duration_trial.md#calendar-with-verified-user-turns) reproduce the new reader. The earlier version is available at commit `05c7c79`.

## Can we fit more evidence in the same space?

**372/429 eligible questions** had at least one marked turn from every required session in the wider reader's input, up from **360/429**. It recovered 15 sets of evidence and lost three. The character budget stayed within the previous limit on every question.

| [500-question comparison](../runs/research/broad-test.json) | Complete evidence on eligible questions | Gained / lost | Complete evidence on 90 count questions | Prompt characters across all 500 |
|---|---:|---:|---:|---:|
| Original five sessions | 360/429 | — | 70 | 4,622,552 |
| Ten, no overall limit | 379/429 | +19 / 0 | 75 | 8,538,627 |
| **Ten, choose by word overlap** | **372/429** | **+15 / −3** | **74** | **4,606,480** |
| Ten, rotate among sessions | 368/429 | +16 / −8 | 73 | 4,605,794 |

- We used the [strict time cutoff](#what-changed-on-real-benchmark-histories). Of 500 questions, 429 had all required evidence available, 41 required a later message and 30 lacked an answer. The count subset includes every answerable question selected by the [count screen](amount_memory.md), even when later records were required.
- [The selector](../experiments/broad_evidence.py) ranks eligible sessions from one history, retrieves up to ten, then sorts excerpts by the number of distinct terms shared with the question. It takes whole excerpts that fit, with ties settled by session rank and source order. The rotation control gives each matching session a turn before selecting a second excerpt. Both restore chronological order before reading.
- The limit counts characters in the final user message, including quotation marks, speaker labels, item numbers, dates and the question. Token counts can differ. The unlimited control keeps the existing per-session excerpt limits. The [CPU run](../runs/research/broad-test.time) took 69.77 s at 0.39 GB peak using the existing five-session input pack. It ran no answer model.
- The scorer uses the benchmark's turn annotations after selection. A marked turn can include text outside its chosen excerpt. **Answer quality remains unmeasured for this variant.** The default reader is unchanged.

### Try the wider reader

Use [broad_reader.answer](../experiments/broad_reader.py) with a loaded MLX reader, the archive tokenizer, and trusted session ranges, timestamps and role-tagged turns from one authorized history. It reopens selected sessions on the tape and returns the original token ranges for its citations. With fewer than five eligible sessions it returns `insufficient_history`.

```python
from broad_reader import answer

reply = answer(reader, tape, tokenizer, bounds, dates, sessions, question, current)
```

To reproduce the coverage comparison after the `time_pack.py` step above, run the following command.

```bash
python experiments/broad_evidence.py --data data/longmemeval_s.json \
  --pack results/strict.reader-pack.json --manifest results/strict-pack.json \
  --out results/broad-test.json
```

## Does following nearby turns improve coverage?

**The best new rule recovered five evidence sets and lost eight.** We kept the original ten-session word-overlap selector. The [500-question experiment](../runs/research/deep-turns.json) capped each alternative at the token count of that question's ten-session input, measured on the final user message with the Qwen3 reader tokenizer.

| Rule | All marked sessions / 429 | Recovered / lost vs overlap | Count subset / 90 | Input tokens across 500 |
|---|---:|---:|---:|---:|
| Ten-session overlap | **372** | — | **74** | 1,271,273 |
| Ten, deeper text search | 367 | 2 / 7 | 73 | 1,266,892 |
| Ten, related words and replies | 369 | 5 / 8 | 72 | 1,264,600 |
| Twenty, deeper text search | 362 | 3 / 13 | 71 | 1,265,917 |
| Twenty, related words and replies | 365 | 7 / 14 | 71 | 1,265,216 |

- The [deeper search](../experiments/evidence_completion.py) reopens eligible conversations, considers the full turns in chunks of up to 800 characters and keeps at most one excerpt per turn. It weighs words by rarity in the pool. For questions directed at the assistant, reply turns are eligible too.
- The related-word variant boosts excerpts sharing less common words with up to eight user messages. It also favors direct replies to those messages on assistant-directed questions. We checked the final serialized token budget after restoring chronological order.
- [CPU run](../runs/research/deep-turns.time) · 791 seconds and 0.43 GB peak. These are turn-level evidence scores on development data. They do not establish that a selected excerpt contains the actual answer or that a generator can use it.

Use the same private pack as above and point `reader` to the Qwen3-4B-Instruct-2507-4bit directory.

```bash
/usr/bin/time -lo results/deep-turns.time python experiments/evidence_completion.py \
  --data data/longmemeval_s.json --pack results/strict.reader-pack.json \
  --manifest results/strict-pack.json --reader-tokenizer "$reader/tokenizer.json" \
  --out results/deep-turns.json
```

## Did the user say zero?

**Unsupported answers fell from 17 to 9 on 30 missing facts.** We designed the [check](../experiments/absence_check.py) after seeing these errors. This [replay](../runs/research/absence.json) measures its effect on the same replies. It needs a fresh test.

| Original restricted group | Answers before | Withheld | Answers after |
|---|---:|---:|---:|
| Evidence available | 383/429 | 6 | 377/429 |
| Required evidence comes later | 19/41 | 2 | 17/41 |
| No answer in the history | 17/30 | 8 | 9/30 |

- For a complete reply of `0`, `zero`, `none` or `never`, require a corresponding negative expression in a cited user message. The same clause must share two content terms with the question, or one for a one-term question. This can still match the wrong subject or date.
- The six explicit refusals and seven invalid replies on missing facts stayed separate. We give no credit for withholding an answer. On eligible questions all **140 exact matches** survived, including **91 with marked citations**. Useful paraphrases could still have been lost.
- The biggest gap is combining sources. For **121** multi-session questions, the prompt showed all marked sessions in **90**, the answer cited all in **21**, and **8** also matched the reference text.
- Wording matters too. For 46 elapsed-time questions, two replies matched the text. The [unit-aware check](../experiments/duration_score.py) could parse 44 labels and accepted nine replies, seven with marked citations. Preference questions use guidance about what the answer should address. Zero literal matches on 30 questions cannot tell us how useful the advice was.

Repeat after the paired reader run, using the same shell variables. Only the aggregate results are public.

```bash
python experiments/absence_check.py "${inputs[@]}" "${checks[@]}" \
  --audit results/strict-check.json --trial results/strict-reader.json \
  --progress results/strict-reader.progress.json --out results/absence.json
```

## What if we give the reader the marked messages?

**27 of 429 eligible questions lack a marked turn in at least one required session.** The [input audit](../runs/research/marked-input.json) found 15 temporal, ten multi-session and two update questions with this limitation. The session exists before the cutoff, but our strict turn-level citation test cannot pass on that question.

| Original restricted reader | Eligible | Complete marks | Incomplete marks |
|---|---:|---:|---:|
| Questions | 429 | 402 | 27 |
| Prompt showed marked evidence in every required session | 360 | 360 | 0 |
| Reply cited marked evidence in every required session | 203 | 203 | 0 |
| Exact text | 140 | 137 | 3 |
| Exact text and marked evidence | 91 | 91 | 0 |

- The 429-question result stays the primary time-restricted score. The 402-question subset lets us isolate how well the same reader uses idealized evidence. A benchmark mark does not guarantee the excerpt alone is sufficient.
- The [diagnostic reader](../experiments/marked_turns.py) uses privileged annotations to select 752 complete messages. It preserves speaker, time and source order, and uses the same 4-bit model, prompt, generation budget and retry as the restricted reader. The answer labels, question categories and annotation fields stay out of the prompt.
- Compare gains and losses on the same questions. Report separately the 360 where the ordinary prompt already included marked turns and the 42 where it missed at least one. The trial changes both evidence selection and amount of surrounding context. It cannot measure normal retrieval, missing-fact refusals or official judge accuracy.

Run after the paired time trial. Use your own preflight file because it binds local predictions and timings.

```bash
base=(--audit results/strict-check.json --trial results/strict-reader.json --progress results/strict-reader.progress.json)
python experiments/marked_turns.py "${inputs[@]}" "${checks[@]}" "${base[@]}" \
  --preflight --out results/marked-input.json
/usr/bin/time -lo results/marked-402.time python experiments/marked_turns.py \
  "${inputs[@]}" "${checks[@]}" "${base[@]}" --frozen results/marked-input.json \
  --reader "$reader" --out results/marked-402.json
```

### How much did the marked messages help?

**The reader gained 47 exact answers and lost 23.** All 402 questions in this [paired comparison](../runs/research/marked-402.json) had at least one marked turn per required session. Both prompts used the same frozen Qwen3-4B model and question time.

| Same questions | Ordinary prompt, exact | Marked messages, exact | Ordinary, exact with citations | Marked, exact with citations |
|---|---:|---:|---:|---:|
| **All 402** | **137** | **161** | **91** | **128** |
| Marked evidence already shown, 360 | 135 | 154 | 91 | 124 |
| At least one marked session missed, 42 | 2 | 7 | 0 | 4 |

| Question type | Count | Ordinary, exact | Marked, exact | Gained / lost |
|---|---:|---:|---:|---:|
| Across sessions | 111 | 21 | 46 | 29 / 4 |
| Dates or durations | 72 | 8 | 7 | 2 / 3 |
| Changed facts | 69 | 33 | 34 | 10 / 9 |
| User messages | 64 | 46 | 45 | 3 / 4 |
| Assistant messages | 56 | 29 | 29 | 3 / 3 |
| Preferences | 30 | 0 | 0 | 0 / 0 |

- **Interpretation** · Filtering to marked messages helped most when the answer spanned conversations. Even when the original prompt already covered all required sessions, exact answers increased by 19. The shorter inputs also removed context, which could explain some losses. This experiment cannot isolate the effect of each change.
- **Scoring** · Mean word F1 rose from 43.64% to 52.95%. The control answered 394 questions, declined eight and had no malformed replies. Complete marked citations rose from 203 to 320. A marked message can still support the wrong conclusion. Literal equality cannot score a recommendation against a personalization rubric.
- **Cost** · The control used 752 preselected messages. Its [process peak](../runs/research/marked-402.time) was 3.75 GB. Median generation time was 1.46 s on a shared GPU. This excludes live search. A real system needs to choose messages without access to the benchmark annotations.

### Does one additional message change an answer?

On **88 multi-session questions**, the restricted prompt already included every marked message verbatim in the same order. The [paired baseline](../runs/research/extra-input.json) had **19/88** exact answers with the retrieved excerpts and **41/88** with only the marked messages. Removing surrounding text fixed 25 answers and lost three. This subset was selected after the previous run.

| Evidence shown to Qwen3-4B | Exact / 88 | Exact with marked citations | Fixed / lost vs marked only | Cited the extra message |
|---|---:|---:|---:|---:|
| Marked messages only | 41 | 26 | — | — |
| Add one message with fewer shared words | 35 | 24 | 2 / 8 | 13 |
| Add one message with more shared words | 34 | 20 | 3 / 10 | 15 |

Both additions hurt on this subset. Switching from lower to higher overlap gained one answer and lost two. These [176 new readings](../runs/research/extra-88.json) give little reason to favor a word-overlap filter. They do show how a reader can miss an answer even with the same evidence in view. Median reader time was 1.45 s. The [process](../runs/research/extra-88.time) peaked at 3.62 GB.

- [Freeze two prompts](../experiments/extra_turn.py) per question. Start from the marked messages and add one unmarked user excerpt from the restricted input. Both options come from the same session and occupy the same slot relative to the marked evidence. The shorter excerpt must have at least 80% as many characters as the longer one.
- Choose the pair with the largest difference in unique words shared with the question. Break ties in source order. Keep all 88 pairs even when the model missed the original question. A message without a benchmark mark can still help.
- Score exact answers, gains and losses, and citations to the additional message. Both variants use benchmark labels to construct the prompt. Neither is a deployed retrieval method.

Use the previous reader run, its private progress file and the time-trial arguments above.

```bash
extra=("${inputs[@]}" "${checks[@]}" "${base[@]}" --report results/marked-402.json
       --marked results/marked-402.progress.json)
python experiments/extra_turn.py "${extra[@]}" --preflight --out results/extra-input.json
/usr/bin/time -lo results/extra-88.time python experiments/extra_turn.py \
  "${extra[@]}" --frozen results/extra-input.json --reader "$reader" --out results/extra-88.json
```

### Prepare replies for LongMemEval evaluation

The [local exporter](../experiments/judge_export.py) checks the saved answers against the paired trial and writes the [official input format](https://github.com/xiaowu0162/LongMemEval/blob/main/README.md#L76-L90). It performs no remote evaluation. Keep both files private. The upstream evaluation script sends the question, reference and proposed answer to the selected judge.

| Export | Answers | Explicit Unknown | Invalid | Insufficient history |
|---|---:|---:|---:|---:|
| All dates | 442 | 33 | 25 | 0 |
| Through question time | 419 | 42 | 33 | 6 |

- Each policy covers the same 500 question IDs. The all-dates export substitutes the 59 changed prompts. The other 441 have identical model inputs. Use the all-dates version for comparison with whole histories.
- Only an explicit refusal becomes `Unknown`. Invalid replies and missing inputs become empty strings. Report these separately even if a judge accepts them as refusals.
- A judge score would need the model version, prompt and scoring rules. Our exact-match scores do not estimate that score.

```bash
for policy in all_dates restricted; do
  python experiments/judge_export.py "${inputs[@]}" "${checks[@]}" "${base[@]}" \
    --mode "$policy" --out "results/$policy.jsonl"
done
```
