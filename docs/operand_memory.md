# Can the reader calculate an answer from several statements?

**Dates improved. Counts still failed often.** We kept each selected statement, its turn, date and character range. We calculated answers on CPU and checked that every cited phrase reopened in an eligible original user message.

## Real conversations

| [Eligible questions](../runs/research/operand-real.json) | Duration attempts / 55 | Correct quantity | With all marked sessions | Count attempts / 89 | Correct quantity | With all marked sessions | Refused missing / 11 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Quote from five short statements | 10 | 0 | 0 | 59 | 14 | 5 | 6 |
| Words and arithmetic | 9 | 9 | 8 | 7 | 1 | 1 | 11 |
| BGE and arithmetic | 12 | **11** | **10** | 7 | 2 | 1 | **11** |

- **Scope** · The [trial](../experiments/operand_trial.py) screened 163 LongMemEval-S questions. We excluded seven duration and one count question from the positive denominators because they required later sessions. The remaining 11 missing questions test refusals. This dataset has been used for development.
- **Inputs** · Rank at most ten conversations in the authorized history by speaker and words after applying the cutoff. Reopen full user messages and shortlist up to 24 matching statements. MiniLM reads the first five. The [calculator](../experiments/operands.py) ranks candidate events using word overlap or a blend of overlap and BGE-small similarity with dates and numbers masked for ranking.
- **Arithmetic** · Relative dates use each message's own date. Weeks and months must be whole units. Counts use dated events, distinct names or explicit quantities. The first version struggles with month filters, ordinary nouns and repeated descriptions. Its count results do not justify replacing the existing reader.
- **Scoring** · Freeze all responses before reading labels. Durations use the [unit-aware comparison](../experiments/duration_score.py). Counts require a single nonnegative integer with an optional matching unit. This excludes some matching phrases. The stronger column also requires a marked turn from every required session. It does not guarantee that the model interpreted those turns correctly.
- **Controls** · Reordering retrieved messages and separately adding a duplicate, an assistant echo or a future correction left the shortlist unchanged in all 489 checks. These perturbations occur after session ranking. The [CPU process](../runs/research/operand-real.time) took 39 seconds and peaked at 0.59 GB.

## Independent synthetic trial

| [48 new histories](../runs/research/operand-fresh.json) | Durations / 12 | Event or distinct counts / 12 | Sums / 12 | Refused missing / 12 |
|---|---:|---:|---:|---:|
| Quote | 0 | 0 | 0 | 8 |
| Words and arithmetic | 9 | 1 | 7 | 10 |
| BGE and arithmetic | 9 | 0 | 8 | 10 |

- An independent agent wrote the [stories and labels](../experiments/fixtures/operands.json) before seeing predictions. Positive cells require the correct quantity and exact set of supporting turns. The first reader mistook a considered donation for a completed one and missed a correction to a purchase date.
- All 144 shortlist controls passed. The [CPU run](../runs/research/operand-fresh.time) took 4.55 seconds and peaked at 0.31 GB. The supplied histories are short and require no conversation search.

## Reproduce

Set up [BGE-small](history.md#reproduce-locally), the [extractive reader](extractive_memory.md#reproduce) and the [pinned LongMemEval-S data](conversation_search.md#reproduce). Only aggregate scores and digests are published for the real conversations.

```bash
mkdir -p results
models=(--encoder "$HOME/models/kv-rebuild/dense" --reader "$SPAN_MODEL")
/usr/bin/time -lo results/operand-fresh.time python experiments/operand_trial.py \
  "${models[@]}" --out results/operand-fresh.json
/usr/bin/time -lo results/operand-real.time python experiments/operand_trial.py \
  "${models[@]}" --data data/longmemeval_s.json --out results/operand-real.json
```

## Does matching the action help?

**The new rules got 20 of 36 answers with their sources on 48 fresh histories. They answered none of the real questions.** We kept them experimental.

| [Second set of 48 stories](../runs/research/action-fresh.json) | Supported durations / 12 | Supported events / 12 | Supported sums / 12 | Correct refusals / 12 |
|---|---:|---:|---:|---:|
| Earlier word-based arithmetic | 8 | 1 | 3 | 9 |
| Check actor, action and date | 8 | 4 | 7 | 11 |
| Also check noun categories | **8** | **5** | **7** | **11** |

- [Action matching](../experiments/action_counts.py) uses the original first-person statement and filters by calendar scope. Counts group events by day, distinct objects by wording and increments by date and quantity. Those rules can merge different events or miss a paraphrase.
- [Optional word categories](../experiments/noun_types.py) use the noun relationships in [WordNet](https://www.nltk.org/howto/wordnet.html). For example, “I played chess” does not add an instrument. A word may have multiple meanings. The dictionary does not resolve intent.
- On the [48 development stories](../runs/research/action-repeat.json), the category version got **33/36** supported answers and declined all 12 missing ones. In the [fresh histories](../experiments/fixtures/operands2.json), it got **20/36**, answered one incorrectly and declined 15 answerable questions. It also guessed once on the 12 missing cases.
- In the [LongMemEval-S run](../runs/research/action-real.json), the correction rule screened out unrelated statements containing common words. The count parser recognized just 12 of the 98 question forms. Neither new rule supplied a single answer. Full refusal cannot demonstrate reliability.
- [Development](../runs/research/action-repeat.time), [fresh](../runs/research/action-fresh.time) and [real](../runs/research/action-real.time) processes peaked at 0.10, 0.10 and 0.40 GB respectively. We repeated each category-based answer under three perturbations after retrieval. All 777 checks preserved the complete result, including abstentions.

Download the [WordNet archive](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip) outside the repository. The script checks the file before reading.

```bash
export WORDNET="$HOME/models/kv-rebuild/wordnet.zip"
python experiments/action_trial.py --wordnet "$WORDNET" --out results/action-repeat.json
python experiments/action_trial.py --wordnet "$WORDNET" --fresh --out results/action-fresh.json
python experiments/action_trial.py --wordnet "$WORDNET" --data data/longmemeval_s.json --out results/action-real.json
```

### Can an earlier correction erase a later fact?

The optional `--scoped` check compares uncertainty and corrections against the selected subject and event time. A newer statement can supersede an older correction. An unrelated “I am not sure” no longer cancels a bicycle purchase. These are repeated tests after examining failures. Only the category-based reader changes.

| Repeat | Supported durations | Supported counts and sums | Correct refusals | Peak process |
|---|---:|---:|---:|---:|
| [First 48](../runs/research/corrected-repeat.json) | 9/12 | 24/24 | 12/12 | [0.10 GB](../runs/research/corrected-repeat.time) |
| [Second 48](../runs/research/corrected-repeat2.json) | 9/12 | 12/24 | 11/12 | [0.10 GB](../runs/research/corrected-repeat2.time) |
| [LongMemEval-S](../runs/research/corrected-real.json) | 4/55 | 0/89 | 11/11 | [0.39 GB](../runs/research/corrected-real.time) |

All four attempted real answers had the correct number, unit and support. None matched the exact reference text. The earlier embedding-assisted reader got 10 supported durations. We retained it as the stronger baseline. The scoped rule still leaves the large majority unanswered.

To reproduce, add `--scoped` to the three commands above and change the output filenames to `corrected-repeat.json`, `corrected-repeat2.json` and `corrected-real.json`, respectively.

## Can Qwen choose the operands?

The [input check](../runs/research/quantity-audit.json) found a date in a marked message from every required session for **34 of 55** eligible duration questions. This limits the coverage of a strict date calculator. A marked message can contain several statements, so the selected clause may still be irrelevant.

| Eligible cases | All required sessions represented by marked turns | Each also has a recognized date | Each also has an explicit number outside a date |
|---|---:|---:|---:|
| Durations | 51/55 | 34/55 | 4/55 |
| Counts | 58/89 | 2/89 | 38/89 |

- **Inputs** · Select up to 16 statements from the top ten sessions of one history. Only user statements available by the question timestamp can enter a prompt. Reopen each statement by session, turn and character range. The [audit](../runs/research/quantity-audit.time) took about 18 seconds with 0.36 GB peak process memory.
- **Comparison** · The [paired trial](../experiments/quantity_trial.py) asks Qwen3-4B to cite statements and provide either a number or an operation. Both prompts share the same evidence and question, alternate order and allow 64 generated tokens. The input check alone measures no answer accuracy.
- **Checks** · The [calculator](../experiments/quantity_plan.py) accepts four operations. Count distinct cited IDs, add explicit quantities, compare one date with the question date, or compare two dates. It checks the requested operation type, sources, dates, units and integer syntax. It cannot establish that two different statements describe different events. A wrong choice can yield a perfectly computed wrong answer.
- **Failures** · Empty arrays count as refusals. Malformed replies, repeated IDs, unsupported numbers and partial weeks or months count separately as invalid. No model-generated code runs.

Use the same [dataset](conversation_search.md#reproduce) and [Qwen3 checkpoint](reader_trial.md#repeat-locally).

```bash
python experiments/quantity_trial.py --audit --data data/longmemeval_s.json \
  --out results/quantity-audit.json
python experiments/quantity_trial.py --data data/longmemeval_s.json \
  --model "$HOME/models/kv-rebuild/Qwen3-4B-Instruct-2507-4bit" \
  --out results/quantity-real.json
```

### Which operations worked?

**15/55 eligible time questions** had the correct quantity with marked sources from every required session. Counting still failed. The [paired run](../runs/research/quantity-real.json) used the same 163 questions and the same up-to-16 excerpts per question for both prompts.

| Eligible cases | Attempts | Right quantity | Right quantity with sources | Invalid responses |
|---|---:|---:|---:|---:|
| Ask for a number and IDs, durations | 0/55 | 0 | 0 | 50 |
| Ask for dates and compute, durations | **20/55** | **16** | **15** | 31 |
| Ask for a number and IDs, counts | 0/89 | 0 | 0 | 74 |
| Ask for a count or sum, counts | 2/89 | 1 | 0 | 72 |

- **Format failure** · The direct prompt never produced a valid answer in its required JSON format. The zeros measure the failure of that interface. We cannot use that baseline to infer an improvement in reasoning.
- **Missing facts** · Each method declined 10/11 questions with missing evidence. One reply per method was invalid. On eight questions requiring later evidence, the operation prompt attempted two answers and got both wrong.
- **Cost** · Median generation time was 3.20 s for direct answers and 2.94 s for operations on nonempty prompts. The [last process](../runs/research/quantity-real.time) reused 146 of 326 saved replies. The [first process](../runs/research/quantity-real-start.time) peaked at 3.58 GB and the [highest recorded peak](../runs/research/quantity-real-peak.time) was 3.62 GB. We verified that both modes used the original input audit's task digest.

### Was the direct answer hidden by formatting?

**Yes, but recovering the number did little for reliability.** After inspecting the format failures, we tried one alternative on the same saved outputs. The [parser](../experiments/quantity_format.py) also accepts a quoted unsigned number followed by integer source IDs. For example, `["5",1,2]` represents five with citations to statements 1 and 2. A bare array of integers is ambiguous and still fails.

| [Reinterpreted direct answers](../runs/research/quantity-format.json) | Accepted | Correct quantity | Correct with marked sources |
|---|---:|---:|---:|
| Counts | 61/89 | 13 | 5 |
| Durations | 42/55 | 5 | 3 |

Of 128 invalid replies across all 163 questions, 107 were accepted under this extra rule. There were 85 wrong attempts across the two eligible groups, plus three guesses using incomplete histories and one with missing evidence. The strict results remain unchanged. This is a diagnostic chosen after inspecting failures.

The [replay](../runs/research/quantity-format.time) needs the matching private `quantity-real.progress.json` alongside the report. It checks all original parsed decisions and records a new digest of the raw replies. The original run did not fingerprint rejected text, so the strict decision digest alone cannot authenticate that text.

```bash
python experiments/quantity_format.py --trial results/quantity-real.json \
  --data data/longmemeval_s.json --out results/quantity-format.json
```

## Does the order of evidence change a date calculation?

The [date selector](../experiments/event_choice.py) asks about each event separately. Qwen picks a source letter or X for missing evidence. The [trial](../experiments/event_choice_trial.py) reverses the order, relabels the same statements and maps both sets of choices back to their original sources. The calendar code checks the dates and computes the answer.

- **Coverage before inference** · The [input audit](../runs/research/events-order-input.json) found a supported question form and at least one statement on 51 of 65 time questions. Of 55 questions with all evidence available by the cutoff, 44 reached selection and 29 had recognized dates in marked turns from all required sessions.
- **Controls** · We compare the original order, the reverse order, requiring both to agree, [checking for missing evidence](paired_evidence.md) on the first choice and requiring both checks. The same time cutoff and 16-statement limit apply throughout. A letter gets selected by comparing scores only among permitted letters and X. The trial records how often the unconstrained winner was outside that set.
- **Limits** · A refusal includes a missing choice, an unsupported question form, a tie or a calendar check that fails. An evidence match requires a marked turn in each required session. The answer still needs to pass the separate [unit check](duration_trial.md#did-it-get-the-duration-right). Source agreement alone cannot establish correctness.

```bash
reader="$HOME/models/kv-rebuild/Qwen3-4B-Instruct-2507-4bit"
python experiments/event_choice_trial.py --data data/longmemeval_s.json \
  --preflight --out results/events-order-input.json
python experiments/event_choice_trial.py --synthetic --reader "$reader" \
  --out results/event-choice-synthetic.json
python experiments/event_choice_trial.py --data data/longmemeval_s.json \
  --reader "$reader" --out results/event-choice-real.json
```

### What did changing the order cost?

**All 15 attempted durations passed the unit and citation checks.** This covers just 15/55 eligible questions. Reversing the statements left eight attempts, seven with the right citations.

| [LongMemEval-S duration questions](../runs/research/event-choice-real.json) | Attempted / 55 | Correct quantity | Correct with marked sources |
|---|---:|---:|---:|
| Word match | 9 | 9 | 8 |
| Model, original order | 15 | 15 | 15 |
| Model, reverse order | 8 | 8 | 7 |
| Require agreement | 7 | 7 | 7 |
| Original with evidence check | 15 | 15 | 15 |
| Require agreement and check | 7 | 7 | 7 |

- The model chose the same source list under both orders for 22/51 questions sent to it. Only eight lists were identical and complete. The final answer or refusal changed nine times. Different source selections can still lead to the same decision.
- Only **two of the 15** quantities from the original order matched the reference wording. All 15 passed the separate unit check. All methods withheld answers on three missing cases and seven requiring later evidence. These 65 questions are a development subset.
- In the [synthetic run](../runs/research/event-choice-synthetic.json) the original order gave 9/12 correct with support and declined all four missing questions. Requiring agreement reduced correct answers to seven.
- Timing includes both orders and additional checks for active questions. Medians were 2.61 s on benchmark histories and 0.83 s on synthetic cases. Process peaks were [3.89 GB](../runs/research/event-choice-real.time) and [3.09 GB](../runs/research/event-choice-synthetic.time), respectively.
