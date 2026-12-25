# Can we trace a memory answer to its original messages?

A search hit identifies a conversation. The [cited reader](../experiments/cited_reader.py) can return individual excerpts with their speaker, date and positions in the lossless token archive.

## How often did the answer and the source agree?

**86 of 470 answerable questions** had an exact answer and a citation to a marked turn in every required session. The model saw numbered excerpts from five retrieved sessions. It could cite only those excerpts.

| LongMemEval-S, same questions | [Short answer](../runs/research/reader-4b.json) | [Answer with citations](../runs/research/citation-4b.json) |
|---|---:|---:|
| Normalized exact answers | 141/470 | 144/470 |
| Mean word F1 | 45.16% | 40.53% |
| Correctly said “Unknown” | 14/30 | 1/30 |
| Declined answerable questions | 35/470 | 14/470 |
| Malformed replies | No format check | 59/500 |
| Median reader time | 3.14 s | 5.34 s |
| Peak process | [3.86 GB](../runs/research/reader-4b.time) | [4.10 GB](../runs/research/citation-4b.time) |

**What changed?** Both used the same Qwen3-4B checkpoint, five ranked conversations and greedy decoding. The second run numbered and quoted the messages, changed the instructions and examples, and allowed 80 generated tokens instead of 40. It gained 33 exact matches and lost 30. Of the 30 unanswerable questions, the model attempted 10, declined one and returned 19 malformed replies. We count malformed replies as failures. The short-answer reader remains the better choice for the tested refusal score.

### Where did we lose the evidence?

| First failed check | Questions | Exact answers |
|---|---:|---:|
| Retrieval missed a required session | 35 | 3 |
| A required session lacked a marked turn in the excerpts | 26 | 6 |
| Marked turns were available but citations missed at least one required session’s evidence | 187 | 49 |
| All required sessions had a marked turn cited | 222 | 86 |

The [audit](../runs/research/citation-4b-audit.json) verified **2,232 cited ranges** against the original input pack. **409/470** prompts included excerpts of marked turns from every required conversation. The reader cited such turns in **222/470** cases. Even among those, 136 replies missed the reference wording. The [audit process](../runs/research/citation-4b-audit.time) used the private data after inference and peaked at 1.85 GB.

## What do the checks prove?

| Check | What it establishes |
|---|---|
| Archive round trip | The text shown to the reader can be recovered at the reported token range. |
| Valid citation | The model selected an excerpt within the five authorized search results. |
| Session coverage | Its citations include every session required by the benchmark. |
| Turn coverage | In each required session, the reader cited at least one turn marked as evidence. |
| Normalized exact answer | The words and numbers match the reference under the [existing scorer](public_qa.md). |

A citation can point to a real message that fails to support the answer. A partial excerpt can omit crucial words in the same marked turn. We measure each condition separately. LongMemEval-S uses a different official answer judge.

## Where did the excerpts come from?

- **15,225 verified excerpts across 500 questions.** The [pack step](../experiments/citation_pack.py) regenerated 13 archives of 4,194,304 tokens, compared their digests to the [original rankings](../runs/overnight/public-qa.json) and recovered each excerpt from its original token range. This [took 335 s and peaked at 1.96 GB](../runs/research/citation-pack.time) on a shared M5 MacBook Air.
- **Scope.** We use the same top five sessions within each question's own history as the [4B reader trial](reader_trial.md). Original message boundaries and speaker fields identify each turn. A speaker name inside a message cannot change its assigned role.
- **Unicode.** Qwen's tokenizer applies NFC normalization. One message in the last archive changed character length. We now check the normalized message against the decoded tape and validate its token offsets. This preserves the IDs, including when the original spelling used a decomposed accent.
- **Selection.** Each retrieved session contributes up to 2,800 user characters. For questions about previous replies, the first two hits may also contribute up to 3,000 assistant characters each. Excerpts are limited to 800 characters each and ordered by time.
- **Inference.** The private pack includes no gold answers, question types or evidence labels. The model receives numbered text, dates, speaker roles and a question. It can cite only those numbers. Unknown answers and malformed replies are counted separately.
- **Scoring.** The [trial](../experiments/citation_trial.py) generates all predictions before reading the answer key. It checks source membership and speaker identity, then reports only offsets, counts, measurements and scores. It never publishes conversation text or model replies.

## Reproduce

Use the [pinned dataset](conversation_search.md#reproduce) and [local model setup](reader_trial.md#repeat-locally). The pack and partial predictions contain private text. Keep them in the ignored results directory. Repeat the second command after an interruption to resume with identical inputs.

```bash
mkdir -p results
data=data/longmemeval_s.json
ranks=runs/overnight/public-qa.json
pack=results/citations.reader-pack.json
reader="$HOME/models/kv-rebuild/Qwen3-4B-Instruct-2507-4bit"
/usr/bin/time -lo results/citation-pack.time python experiments/citation_pack.py \
  --data "$data" --rankings "$ranks" --pack "$pack"
/usr/bin/time -lo results/citation-4b.time python experiments/citation_trial.py \
  --data "$data" --rankings "$ranks" --pack "$pack" --reader "$reader" \
  --out results/citation-4b.json
```

## Retry a malformed reply

**Four additional exact answers, eight new guesses where the history lacked an answer.** We retried all 59 malformed replies. On the 40 answerable items this produced 12 answers, 14 refusals and 14 further failures. Four of the 12 matched exactly and cited marked turns. On the 19 unanswerable items the retry answered eight, declined four and failed on seven.

| Across all 500 questions | First attempt | [With one retry](../runs/research/retry-4b.json) |
|---|---:|---:|
| Malformed replies | 59 | 21 |
| Exact answer | 144/470 | 148/470 |
| Exact with marked evidence in all required sessions | 86/470 | 90/470 |
| Correct refusals | 1/30 | 5/30 |
| Attempted answers on missing facts | 10/30 | 18/30 |
| Median reader time including retries | 5.34 s | 5.69 s |

The [second evidence audit](../runs/research/retry-4b-audit.json) checked 2,337 cited ranges. The [retry process](../runs/research/retry-4b.time) peaked at **3.88 GB** and the [offline audit](../runs/research/retry-4b-audit.time) at **1.85 GB**. Against the short-answer baseline this approach gained 33 exact matches and lost 26. Its refusal performance and mean word F1 (41.62%) were worse. We keep this as a development experiment.

The [retry](../experiments/bounded_citations.py) uses the same model, question, excerpts and prompt. It permits either `Unknown` or unique record numbers from the current question. After the source line and the word `Answer`, the model chooses the answer text freely. We take the first complete answer line. A reply that reaches the 80-token limit without completing that line fails.

- The [paired trial](../experiments/retry_trial.py) retries only rows whose first reply failed validation. It preserves every valid reply and every explicit abstention. The model receives no scores or labels.
- The combined report adds the retry time to the original time on each repeated row. Measurements come from separate processes. Each process has its own peak.
- The [audit](../experiments/citation_audit.py) checks that every returned source belongs to the private prompt and the selected history. It separates missing sessions, missing marked turns, available but uncited turns, and citations covering a marked turn in every required session. Multiple excerpts of one marked turn can contain different information. The audit cannot certify that an excerpt entails a reply.

Use the same variables and input files as above. On interruption, repeat the retry command unchanged. Exclude private files and checkpoints from version control.

```bash
/usr/bin/time -lo results/retry-4b.time python experiments/retry_trial.py \
  --data "$data" --rankings "$ranks" --pack "$pack" --reader "$reader" \
  --trial results/citation-4b.json --out results/retry-4b.json
for name in citation-4b retry-4b
do
  python experiments/citation_audit.py --data "$data" --rankings "$ranks" \
    --pack "$pack" --trial "results/$name.json" --baseline runs/research/reader-4b.json \
    --out "results/$name-audit.json"
done
```

For a live question, use `bounded_citations.read((model, tokenizer), records, date, question)` on the authorized excerpts from `cited_reader.select`. Check the returned status and original message spans before relying on the answer.

## Where do answers still fail?

**On questions spanning conversations, 95 of 121 prompts included marked turns from all required sessions. Only five answers both cited the required turns and matched the reference.** Reading and combining evidence remain problems even when search finds it.

| Question type | Questions | Evidence shown | Evidence cited | Exact answer | Both cited and exact |
|---|---:|---:|---:|---:|---:|
| Single session, user | 64 | 64 | 54 | 45 | 37 |
| Single session, assistant | 56 | 53 | 44 | 28 | 23 |
| Single session, preference | 30 | 30 | 17 | 0 | 0 |
| Updated information | 72 | 70 | 25 | 38 | 16 |
| Multiple sessions | 121 | 95 | 29 | 16 | 5 |
| Temporal reasoning | 127 | 97 | 59 | 21 | 9 |
| **All answerable** | **470** | **409** | **228** | **148** | **90** |

[Reader after retry](../runs/research/retry-4b.json) · [Evidence checks](../runs/research/retry-4b-audit.json). Evidence means that each required session contributes an excerpt from a marked turn. Exact answers are counted separately from citations. Open-ended preferences are particularly difficult to score by string equality. A zero here means no normalized text matches.

## Which messages contain the evidence?

**At the same number of excerpts per question, word overlap covered 20 more questions than the model’s citations.** It gained 59 and lost 39. The more complex rule gained 56 and lost 42. Both rules start with the same five ranked conversations within the user’s own history.

| Selection rule | Excerpts across 470 questions | Excerpts from marked turns in required sessions | All required sessions covered by marked turns |
|---|---:|---:|---:|
| Qwen3-4B after retry | 2,243 | 552 | 228/470 |
| Word overlap, matched count | 2,243 | 578 | **248/470** |
| Speaker and neighboring turns, matched count | 2,243 | 566 | 242/470 |
| Word overlap, five per question | 2,350 | 713 | 336/470 |
| Speaker and neighboring turns, five | 2,350 | 686 | 337/470 |
| Speaker and neighboring turns, ten | 4,700 | 789 | 376/470 |

- **Matched count** · Take as many excerpts as Qwen cited on that question, including zero for refusals or malformed replies. This diagnostic depends on knowing the citation count. A fixed limit changes the distribution across questions.
- **Ordering** · [Word overlap](../experiments/message_rank.py) counts distinct stemmed query terms. Ties use conversation rank and source order. The second rule weights uncommon terms, speaker, immediately adjacent turns and conversation rank. It downweights repeated selections from the same conversation or turn.
- **Scoring** · Order all 15,225 excerpts across 500 prompts before consulting the labels or model replies. Exclude 30 unanswerable questions from coverage. A marked turn can be split across excerpts. Neither coverage nor a valid citation proves that the text supports a correct answer.
- **Cost** · Both orderings together took 1.05 s on already retrieved excerpts. Including source verification, the [CPU process](../runs/research/message-selection.time) took 4.68 s and peaked at 0.32 GB. [Raw counts](../runs/research/message-selection.json) · [Scorer](../experiments/message_trial.py).

Use the same private pack and variables as above. The second command creates a shorter private pack for a fresh reader run, preserving the original order, speakers and token offsets. Pass that file as `--pack` to the cited reader and retry commands with new output paths.

```bash
/usr/bin/time -lo results/message-selection.time python experiments/message_trial.py \
  --data "$data" --rankings "$ranks" --pack "$pack" --trial runs/research/retry-4b.json \
  --baseline runs/research/reader-4b.json --out results/message-selection.json
python experiments/shortlist.py --pack "$pack" --rankings "$ranks" --limit 5 \
  --out results/short5.json
```

## What if the reader sees only five excerpts?

**154/470 exact answers and 93 with all required sessions cited.** Instead of filling the prompt with excerpts from all five retrieved conversations, we chose five excerpts total by word overlap and restored their original order. Both tests used the same Qwen3-4B reader and one attempt per question.

| LongMemEval-S | [Original excerpts](../runs/research/citation-4b.json) | [Five excerpts](../runs/research/short5-4b.json) |
|---|---:|---:|
| Prompt included a marked turn from every required conversation | 409/470 | 336/470 |
| Exact answer | 144/470 | **154/470** |
| Exact with a marked turn cited per required conversation | 86/470 | **93/470** |
| Correct refusal | 1/30 | 4/30 |
| Malformed replies | 59/500 | 65/500 |
| Mean word F1 | 40.53% | 44.20% |
| Median reader time | 5.34 s | **1.91 s** |
| Peak process | [4.10 GB](../runs/research/citation-4b.time) | [3.59 GB](../runs/research/short5-4b.time) |

- **Tradeoff** · We gained 37 exact answers and lost 27. Requiring marked citations as well gave 32 gains and 25 losses. Removing text also excluded evidence the reader could need. Of 30 unanswerable questions, nine received guesses and 17 produced malformed replies.
- **Verification** · The [source audit](../runs/research/short5-4b-audit.json) checked 908 cited ranges against the private inputs. A correct citation identifies a marked message, which may only partly support the answer. The [audit peak](../runs/research/short5-4b-audit.time) was 1.83 GB.
- **Timing** · This measures reader time after search. The experiments ran at different times on a shared machine. These are development questions on the original unrestricted histories.

Use the five-excerpt file from the previous step. Keep all input packs and progress files private.

```bash
/usr/bin/time -lo results/short5-4b.time python experiments/citation_trial.py \
  --data "$data" --rankings "$ranks" --pack results/short5.json --reader "$reader" \
  --out results/short5-4b.json
/usr/bin/time -lo results/short5-4b-audit.time python experiments/citation_audit.py \
  --data "$data" --rankings "$ranks" --pack results/short5.json \
  --trial results/short5-4b.json --baseline runs/research/reader-4b.json \
  --out results/short5-4b-audit.json
```

### Does retrying on the same five excerpts suffice?

[Retrying just the 65 invalid replies](../runs/research/short5-retry-4b.json) fixed the formatting of all 65. It gained **three** exact answers. The other 435 replies stayed unchanged.

| Same five excerpts, all dates | First attempt | Constrain the retry |
|---|---:|---:|
| Exact / 470 | 154 | 157 |
| Exact with marked sources / 470 | 93 | 95 |
| Refusals on answerable questions / 470 | 13 | 40 |
| Refusals on missing facts / 30 | 4 | 12 |
| Guesses on missing facts / 30 | 9 | 18 |
| Malformed on missing facts / 30 | 17 | 0 |

- Of the 17 originally invalid missing cases, eight became correct refusals and nine became guesses. Valid syntax alone does not tell the reader when to decline.
- The [source audit](../runs/research/short5-retry-4b-audit.json) checked 1,005 source spans. Peak footprints were [3.44 GB for retries](../runs/research/short5-retry-4b.time) and [1.83 GB for the audit](../runs/research/short5-retry-4b-audit.time). Median combined reader time was 2.00 seconds. The two generation steps ran in separate processes under different loads.

```bash
/usr/bin/time -lo results/short5-retry-4b.time python experiments/retry_trial.py \
  --data "$data" --rankings "$ranks" --pack results/short5.json --reader "$reader" \
  --trial results/short5-4b.json --out results/short5-retry-4b.json
/usr/bin/time -lo results/short5-retry-4b-audit.time python experiments/citation_audit.py \
  --data "$data" --rankings "$ranks" --pack results/short5.json \
  --trial results/short5-retry-4b.json --baseline runs/research/reader-4b.json \
  --out results/short5-retry-4b-audit.json
```

### Can a malformed answer trigger a wider read?

**161/470 exact answers** in a [replay of 500 recorded decisions](../runs/research/compact-qa.json). We tried reading the five most relevant excerpts first, then expanding to the original prompt only on a formatting failure. An explicit refusal always stops the reader.

| Policy | Exact | Exact with marked citations | Correct refusals / 30 | Guesses / 30 | Invalid / 500 | Estimated median |
|---|---:|---:|---:|---:|---:|---:|
| Original prompt with retry | 148 | 90 | 5 | 18 | 21 | 5.69 s |
| Five excerpts, expand on invalid | **161** | **98** | 7 | 17 | 11 | **2.00 s** |
| Original prompt with retry, check first | 148 | 90 | 15 | 14 | 12 | 8.51 s |
| Five excerpts, expand on invalid, check first | 156 | 95 | **16** | **13** | **3** | 5.08 s |

- **Check first** uses the [short reader's refusal](#can-the-same-reader-catch-missing-facts). We never return its uncited answer. It reduced expansions from 65 to 34. We use this option by default in the new function because it reduced guesses.
- **What was replayed** · The two cited readers share the same checkpoint, retrieval and questions. The replay checks the linked source audits and uses only status and refusal flags for routing. Times sum the saved reader intervals for the selected calls. They exclude retrieval. We explored these choices after seeing the development results. A live, unseen evaluation is still needed.
- **Try it** · The [live reader](../experiments/compact_qa.py) accepts the same authorized history as the [time-aware reader](time_memory.md). It enforces the timestamp cutoff and returns original excerpts with their archive spans. The replay uses the earlier unrestricted inputs, so those scores cannot be attributed to the time-filtered reader.

```python
from compact_qa import answer

reply = answer(reader, tape, tok, bounds, dates, sessions, question, date)
if reply["status"] == "answered":
    print(reply["text"], [s["span"] for s in reply["sources"]])
```

Recompute the full table offline with the checked-in reports. No raw conversations or local model are needed for replay.

```bash
python experiments/compact_qa.py --reports runs/research --out results/compact-qa.json
```

## Does a separate model help select messages?

**MiniLM found marked evidence for 33 more questions at five excerpts each.** Both selectors started with the same five conversations from BGE and Qwen search. The [answer comparison below](#generate-answers-using-minilms-top-five-messages) shows how much that helped Qwen.

| How many excerpts per question? | Word overlap | Speaker and nearby turns | MiniLM | MiniLM plus overlap |
|---|---:|---:|---:|---:|
| Match Qwen’s citation count | 248 | 242 | **262** | 255 |
| Five | 336 | 337 | **369** | 354 |
| Ten | — | 376 | **395** | 393 |

- **Denominator** · 470 answerable questions. At most 409 already had a marked turn from every required session in the input. The matched row keeps even the zero counts. MiniLM gained 62 and lost 28 relative to the 228 questions covered by Qwen’s own citations.
- **Method** · [MiniLM](../experiments/message_neural.py) scores each question paired with an excerpt and its speaker. Break ties with lexical rank. For the combined score, add the reciprocal ranks, each with a constant of five added to its zero-based rank. The joint score did worse than using MiniLM alone at all three limits.
- **Cost** · Local inference on the CPU for 15,225 pairs took 357.63 s. The [process peak](../runs/research/message-neural.time) was 0.35 GB. The [report](../runs/research/message-neural.json) contains counts and input fingerprints. No weights were updated.
- **Scope** · The [standalone word index](contrast_memory.md#search-archived-messages-without-model-weights) can search histories without either neural stage. Full-attention reconstruction is a separate Qwen2.5-1.5B experiment.

Use the [MiniLM checkpoint](history.md#reproduce-locally) and the private pack from above. The scores checkpoint belongs in the private results directory.

```bash
VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/bin/time -lo results/message-neural.time python experiments/message_neural.py \
  --data "$data" --pack "$pack" --rankings "$ranks" --trial runs/research/retry-4b.json \
  --control runs/research/message-selection.json --model "$HOME/models/kv-rebuild/rank" \
  --progress results/message-neural.progress --out results/message-neural.json
```

### Generate answers using MiniLM's top five messages

**Six more exact answers on the first attempt.** Qwen gained 20 and lost 14 across the same 470 answerable questions. Both runs allowed messages from all dates. These are development results using normalized string equality. The [time-restricted trial](time_memory.md) asks a different question.

| First attempt | [Word overlap](../runs/research/short5-4b.json) | [MiniLM](../runs/research/mini5-4b.json) |
|---|---:|---:|
| Required sessions represented by marked messages / 470 | 336 | 369 |
| Exact answer / 470 | 154 | 160 |
| Exact and cites marked messages from all required sessions / 470 | 93 | 100 |
| Mean word F1 | 44.20% | 45.63% |
| False refusals / 470 | 13 | 16 |
| Correct refusals / 30 missing facts | 4 | 2 |
| Guesses / 30 missing facts | 9 | 9 |
| Malformed replies / 500 | 65 | 43 |

The [MiniLM source audit](../runs/research/mini5-4b-audit.json) checked 964 cited spans. The [reader](../runs/research/mini5-4b.time) peaked at 3.53 GB and the [separate audit](../runs/research/mini5-4b-audit.time) at 1.83 GB. The reader answered nine missing-fact questions and produced malformed output on 19 others. Better retrieval alone did little to prevent guessing.

| Retry malformed replies only | [Word overlap](../runs/research/short5-retry-4b.json) | [MiniLM](../runs/research/mini5-retry-4b.json) |
|---|---:|---:|
| Exact answer / 470 | 157 | 161 |
| Exact and cites marked messages from all required sessions / 470 | 95 | 100 |
| Mean word F1 | 44.96% | 46.12% |
| False refusals / 470 | 40 | 26 |
| Correct refusals / 30 missing facts | 12 | 10 |
| Guesses / 30 missing facts | 18 | 20 |
| Malformed replies / 500 | 0 | 0 |

The MiniLM version fixed all 43 malformed replies. That added one exact answer and 11 guesses on missing facts. Compared with word overlap after retry, it gained 18 exact answers and lost 14. The [audit](../runs/research/mini5-retry-4b-audit.json) checked 1,051 cited spans. Peak process footprints were [3.36 GB for retries](../runs/research/mini5-retry-4b.time) and [1.83 GB for the audit](../runs/research/mini5-retry-4b-audit.time).

[The selector](../experiments/neural_excerpts.py) accepts the same records, five authorized sessions and question as the lexical reader. It breaks equal MiniLM scores by the original word-overlap ranking, then restores source order. All selected records keep their original speaker, time and archive ranges. This uses a separate model for ranking. Qwen3-4B still writes the answers.

Keep the topic, reader weights, prompt, retry constraints and input histories fixed. Change only the five chosen excerpts. The direct command below uses the saved scores. The live function scores records before selection. A fixed number of excerpts does not ensure equal token counts.

```bash
mini=results/mini5.reader-pack.json
python experiments/neural_excerpts.py --pack "$pack" --rankings "$ranks" \
  --progress results/message-neural.progress --audit results/message-neural.json --out "$mini"
python experiments/citation_trial.py --data "$data" --pack "$mini" --rankings "$ranks" \
  --reader "$reader" --out results/mini5-4b.json
python experiments/retry_trial.py --data "$data" --pack "$mini" --rankings "$ranks" \
  --reader "$reader" --trial results/mini5-4b.json --out results/mini5-retry-4b.json
for name in mini5-4b mini5-retry-4b; do
  python experiments/citation_audit.py --data "$data" --rankings "$ranks" \
    --pack "$mini" --trial "results/$name.json" --baseline runs/research/reader-4b.json \
    --out "results/$name-audit.json"
done
```

## Can the same reader catch missing facts?

**Four fewer guesses, with a cost.** A second prompt suppressed 15 answers to answerable questions. None of those 15 matched the reference exactly, but some contained matching words. Mean word F1 fell from 41.62% to 41.32%.

| Decision on the same 500 questions | Cited reader with retry | Check after an answer | Check first |
|---|---:|---:|---:|
| Exact answers / 470 | 148 | 148 | 148 |
| Both exact and cited / 470 | 90 | 90 | 90 |
| False refusals / 470 | 28 | 43 | 46 |
| Malformed responses to answerable questions | 14 | 14 | 11 |
| Explicit refusals / 30 missing facts | 5 | 9 | 15 |
| Attempts / 30 missing facts | 18 | 14 | 14 |
| Malformed responses to missing facts | 7 | 7 | 1 |
| Estimated median reader time | 5.69 s | 9.00 s | 8.51 s |

- **Replay** · Pair the [short-answer](../runs/research/reader-4b.json) and [cited](../runs/research/retry-4b.json) reports by dataset, retrieval run, model fingerprint and row. Both use the same Qwen3-4B checkpoint and five sessions. The two prompts present the evidence differently.
- **Check after an answer** · If the cited reader answers, suppress the reply when the short reader says Unknown. Leave all other statuses untouched. This preserves all malformed replies as failures.
- **Check first** · If the short reader says Unknown, stop. Otherwise run the cited reader with one formatting retry. Six of the ten additional correct refusals replace cases where the cited reader would have returned malformed output. The other four replace guesses.
- **Limits** · This is a retrospective comparison on the same questions used during development. The times add the saved reader intervals for the calls each policy would make. We have yet to measure the combined policy on fresh questions. Exact string matching can miss valid answers.

[Optional live function and replay script](../experiments/refusal_gate.py) · [Paired counts and timing estimates](../runs/research/refusal-gate.json). To reproduce the decision comparison, run the following from the project root.

```bash
python experiments/refusal_gate.py --baseline runs/research/reader-4b.json \
  --trial runs/research/retry-4b.json --audit runs/research/retry-4b-audit.json \
  --out results/refusal-gate.json
```

## Can a second read help with many citations?

**Both prompts failed.** The reader copied format instructions into its replies and lost all 16 previously exact answers in this group. The [input check](../runs/research/notes-plan.json) selected every previously answered question with over five cited excerpts. This is a development rule suggested by the earlier results.

| Earlier Qwen3-4B replies | More than five citations | Other attempted replies |
|---|---:|---:|
| Answerable questions | 113 | 315 |
| Normalized exact answer | 16 | 132 |
| Cited a marked turn in every required session | 64 | 164 |
| Exact answer with all those citations | 11 | 79 |
| Guesses on missing facts | 6 | 12 |

- **Why try another read?** In 53 of those 64 cases the answer missed the reference wording despite citing marked turns. Some answers may be valid paraphrases. Eighteen of the 113 questions ask about preferences. Eighty involve multiple sessions or time. The difference between groups cannot tell us whether many citations hurt accuracy.
- **Paired comparison** · The [new reader](../experiments/evidence_notes.py) shows only the originally cited excerpts, grouped by session and date in JSON. The two prompts request either a direct answer or one line of dated notes followed by the same answer format. Both use a 192-token generation limit, including notes. The notes instruction adds 20 input tokens per question. The [LongMemEval paper, §5.5](https://arxiv.org/pdf/2410.10813) studied structured reading with known evidence. Our excerpts come from model predictions.
- **Limits** · 119 questions, 1,719 cited excerpts. Neither prompt can find an omitted turn. Eighteen original prompts contained later messages and 17 second reads retain at least one. This trial is separate from the [time cutoff experiment](time_memory.md). Five of the six missing-fact guesses followed a formatting retry. Six cases cannot establish reliable refusal behavior.
- **Scoring** · Preserve the other 381 decisions. Require original source numbers, count clipped output as invalid, and credit only an explicit stand-alone Unknown as a refusal. The parser checks note format only. Report gains and losses on the same questions, exact answers with marked evidence, word F1, missing-fact guesses, invalid replies and time. An improvement should add exact answers with marked evidence without reducing word F1 or increasing guesses or invalid replies.
| [Second read](../runs/research/notes-trial.json) | Direct | Dated notes |
|---|---:|---:|
| Valid answers on 113 answerable questions | 0 | 0 |
| Explicit refusals on 6 missing facts | 1 | 0 |
| Invalid responses / 119 | 114 | 118 |
| Reached generation limit / 119 | 4 | 32 |
| Exact after replacing those 119 decisions / 470 | 132 | 132 |
| Median extra time per selected question | 18.08 s | 39.02 s |

- **Failure** · The literal words “Sources followed by” appeared in 112 direct replies and 104 replies with notes. The code rejected malformed answers without attempting to recover a number from free text. Keep the original reader. The failure leaves the value of notes unresolved.
- **Cost** · The [preparation log](../runs/research/notes-plan.time) covers model file checks and tokenization. The [paired run](../runs/research/notes-trial.time) peaked at 3.61 GB. Each live question used two generations. Keep the private inputs and replies outside Git.

Use the same private pack and local model as [the original run](#reproduce). For an interruption, repeat the last command with the same paths. Each reply is checkpointed.

```bash
args=(--pack results/citations.reader-pack.json --data data/longmemeval_s.json
      --reader "$HOME/models/kv-rebuild/Qwen3-4B-Instruct-2507-4bit")
python experiments/evidence_notes.py "${args[@]}" --preflight --out results/notes-plan.json
python experiments/evidence_notes.py "${args[@]}" --out results/notes-trial.json
```

## Can worked examples fix the format failure?

- The first [paired report](../runs/research/notes-trial.json) used the script at commit `22e7b7f`. The current script preserves the original prompt by default and also counts copied format instructions.
- With `--examples`, the reader sees a correct sum, a refusal and an updated fact before the actual question. Both variants use the same examples. Only the notes variant includes one short line of dated evidence in each supported example.
- The [new input check](../runs/research/notes-examples-plan.json) confirms the same 119 cases, 1,719 excerpts and 192-token answer limit. The longest prompt is 3,067 tokens. [Preparation time](../runs/research/notes-examples-plan.time) excludes generation.
- A separate [paired test](../experiments/notes_twins.py) replaces an essential message with a plausible non-answer. Success requires the correct normalized answer and exactly the required source IDs in one version, then an explicit Unknown in the other. Each prompt starts a fresh generation. Count each story once per mode.

```bash
python experiments/evidence_notes.py "${args[@]}" --examples --preflight --out results/notes-examples-plan.json
python experiments/evidence_notes.py "${args[@]}" --examples --out results/notes-examples.json
```

### Results with examples

**The examples fixed instruction copying. Evidence coverage still fell.** Across [238 new generations](../runs/research/notes-examples.json), no reply copied the format instruction or hit the token limit. The [process](../runs/research/notes-examples.time) peaked at 3.70 GB.

| Same 119 selected questions | Earlier reader | Direct with examples | Notes with examples |
|---|---:|---:|---:|
| Exact answers / 113 | 16 | 14 | **19** |
| Exact with marked turns from every required session | **11** | 5 | 8 |
| Word F1 | 23.53% | 20.36% | **25.27%** |
| Explicit refusals / 6 missing facts | 0 | 6 | 6 |
| Malformed replies / 119 | 0 | 12 | 7 |
| Median additional time | — | 3.92 s | 4.72 s |

- Replacing only these 119 decisions with the notes version changes exact answers from 148 to **151/470** across the full benchmark and correct refusals from 5 to **11/30**. It gains twelve exact answers and loses nine. Supported exact answers fall from 90 to **87/470**.
- All six missing examples were previous guesses. They are a small, selected sample. With notes, 63 answerable questions got valid answers, 43 got explicit refusals and seven got malformed replies. The loss of supporting citations and new invalid replies disqualify this as a default.
- These results concern the earlier all-dates evidence pack. They do not measure a time-restricted reader or generalize to the removal tests below.

### What happens when one fact disappears?

**Zero of twelve pairs passed with either prompt.** An independent author provided [twelve short histories](../experiments/fixtures/notes-twins.json). Both versions have the same questions, timestamps, message count and speakers. Only one essential message changes. The [48 generations](../runs/research/notes-twins.json) used a separate prompt for every version in hash order. The [process peak](../runs/research/notes-twins.time) was 3.36 GB.

| Worked examples | Correct answer and exact source IDs / 12 | Explicit Unknown / 12 missing | Guesses / 12 missing | Malformed / 24 | Passed both / 12 |
|---|---:|---:|---:|---:|---:|
| Direct | 7 | 0 | 10 | 3 | 0 |
| Dated notes | 8 | 0 | 7 | 5 | 0 |

**Rejected approach.** The [experimental checker](../experiments/claim_check.py) requires a normalized fact in a cited user statement or tries a sum or date difference over all eligible user statements. It can suppress guesses even when the model would answer. A system withholding an answer differs from the model explicitly refusing.

| [Paired replay](../experiments/claim_audit.py) | Correct with exact evidence | Withheld on missing | Both |
|---|---:|---:|---:|
| [Direct plus checker, development](../runs/research/claim-paired.json) | 12/12 | 12/12 | 12/12 |
| Dated notes plus checker, development | 12/12 | 11/12 | 11/12 |
| [Arithmetic alone, fresh totals](../runs/research/claim-unseen.json) | 0/8 | 8/8 | 0/8 |
| Arithmetic alone, fresh intervals | 4/8 | 6/8 | 3/8 |

- We tuned these rules on the twelve development stories. We froze them before testing the sixteen math pairs in [a separate set](../experiments/fixtures/notes-unseen.json). The standalone calculation has no reader output for the eight fact updates. We exclude them from those math rows.
- On [163 LongMemEval questions](../runs/research/claim-real.json) with the [same selection of up to 16 excerpts](operand_memory.md), it attempted only one of 89 eligible counts and none of 55 eligible durations. The single attempt was wrong. Withholding every answer on the eleven missing and eight late cases does little good here.
- The rules can confuse a third party with the user, ignore punctuation in identifiers and count the wrong activity. These are negative controls. Keep them out of the default reader.
- Timing logs cover the [development replay](../runs/research/claim-paired.time), [fresh arithmetic](../runs/research/claim-unseen.time) and [LongMemEval arithmetic](../runs/research/claim-real.time). Keep the reader's private progress file alongside its output.

```bash
python experiments/notes_twins.py --reader "$HOME/models/kv-rebuild/Qwen3-4B-Instruct-2507-4bit" \
  --fixtures experiments/fixtures/notes-twins.json --out results/notes-twins.json
python experiments/claim_audit.py --fixtures experiments/fixtures/notes-twins.json \
  --baseline results/notes-twins.json --out results/claim-paired.json
python experiments/claim_audit.py --fixtures experiments/fixtures/notes-unseen.json \
  --out results/claim-unseen.json
python experiments/claim_audit.py --data data/longmemeval_s.json --out results/claim-real.json
```

### Does checking both answers help on new pairs?

We ran the reader on **24 additional pairs** whose arithmetic we had already tested separately. Each pair requires a correct answer with exactly the marked source IDs on one history and a refusal on the history with a missing fact.

| Approach | Answer with exact sources / 24 | Withheld on missing version / 24 | Passed both / 24 |
|---|---:|---:|---:|
| Direct | 10 | 0 | 0 |
| Dated notes | 14 | 0 | 0 |
| Direct with rule checks | 12 | 17 | 7 |
| Dated notes with rule checks | 12 | 19 | 8 |

- The [reader](../runs/research/notes-unseen-result.json) produced 96 replies. On histories with missing evidence, the direct version guessed 23 times and produced one malformed reply. Notes guessed 20 times and produced four malformed replies. Neither produced an explicit refusal.
- The [checker](../runs/research/claim-unseen-checked.json) can suppress an answer or calculate a replacement. With notes it passed five of eight updates, three of eight intervals and **zero of eight sums**. Rejecting more answers masked some errors but also lost two grounded answers overall.
- [Reader peak](../runs/research/notes-unseen-result.time) was 3.37 GB. The [separate checks](../runs/research/claim-unseen-checked.time) reused the saved replies and peaked at 65 MB. These synthetic cases and the LongMemEval results both argue against relying on the rules alone.

```bash
python experiments/notes_twins.py --reader "$HOME/models/kv-rebuild/Qwen3-4B-Instruct-2507-4bit" \
  --fixtures experiments/fixtures/notes-unseen.json --out results/notes-unseen-result.json
python experiments/claim_audit.py --fixtures experiments/fixtures/notes-unseen.json \
  --baseline results/notes-unseen-result.json --out results/claim-unseen-checked.json
```

## Does the same reader work on different conversations?

We froze the [compact reader](../experiments/compact_qa.py) and prepared **98 questions on ten LoCoMo histories**. The [input record](../runs/research/locomo-input.json) binds the code, tokenizer, archive, question sample and order before inference. The [preflight process](../runs/research/locomo-input.time) peaked at 0.42 GB. It checked the archive and ran no model.

| Archive contents | Verified |
|---|---:|
| Token IDs recovered in order | 4,194,304 |
| Conversation tokens | 195,885 |
| Sessions and human messages | 272 and 5,882 |
| Token tape | 3,053,279 bytes |
| Serialized session ranges and turn lengths | 26,593 bytes |

- **Scope** · The [trial](../experiments/conversation_transfer.py) places the ten histories at different offsets in the original Python input. The rest of the 4M tokens are filler. A question can access only its own conversation. The reader restores it from token ranges, ranks the sessions, chooses five and reads selected excerpts. This measures scoped memory. It cannot establish unrestricted retrieval across all four million positions.
- **Input** · Both people are human speakers. Each statement retains a name and the original text. We omit pictures, automatic captions, observations and summaries. Each question uses the timestamp of the last session with messages in that history. Standalone dates with no messages are ignored.
- **Sampling** · Take two questions in each available category per history, ordered by a fixed hash of conversation and question indices. One history has no category 3 questions. The model receives neither categories nor gold evidence. The experiment covers 78 ordinary and 20 adversarial questions.
- **Scoring** · Freeze decisions before comparing them with the annotations. Record normalized exact match, word F1, all annotated message IDs cited and explicit refusals on category 5. Malformed responses fail. These local rules and text-only inputs differ from the [LoCoMo paper](https://aclanthology.org/2024.acl-long.747/) and [upstream evaluator](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/task_eval/evaluation.py).
- **Data** · Download the [pinned upstream data](https://github.com/snap-research/locomo/tree/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data) separately. Keep the input and progress file private. Only aggregate metrics and fingerprints belong in the repository.

```bash
mkdir -p results "$HOME/datasets/locomo"
file="$HOME/datasets/locomo/locomo10.json"
curl -fsSL https://raw.githubusercontent.com/snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json -o "$file"
python experiments/conversation_transfer.py --data "$file" \
  --preflight --out results/locomo-input.json
/usr/bin/time -lo results/locomo-98.time python experiments/conversation_transfer.py \
  --data "$file" --reader "$HOME/models/kv-rebuild/Qwen3-4B-Instruct-2507-4bit" \
  --preflight-record results/locomo-input.json --out results/locomo-98.json
```

### What did the reader answer?

**10/78 matched the reference words. Six of those cited all the annotated evidence.** In this [separate test](../runs/research/locomo-98.json) the reader opened all required sessions for 56 questions. Both retrieval and reading still limit performance.

| Stage | Result on 78 ordinary questions |
|---|---:|
| Retrieved sessions contain all annotated message IDs | 56 |
| Cited every annotated message ID | 25 |
| Attempted / explicitly declined / malformed | 65 / 10 / 3 |
| Exact / exact with all citations | 10 / 6 |
| Mean word F1 across all 78 | 34.49% |

- Two of the 78 have no annotated IDs and one includes an ID absent from the conversation. All three fail the complete-evidence checks. Exact wording can penalize valid paraphrases.
- Median time was 9.27 s after model and archive setup, including restoring the history, searching and generating. [Peak process footprint](../runs/research/locomo-98.time) was 4.29 GB. Another job shared the GPU.

### Do the checks for unsupported replies transfer?

We fixed the [speaker and negative checks](../experiments/speaker_check.py) before scoring the completed trial. They use the cited turns, their trusted speaker tags and the question. If exactly one speaker is named, at least one cited turn must be theirs or name them. With both checks enabled, any [explicit negative](time_memory.md#did-the-user-say-zero) must also come from a qualifying turn.

| [Replay](../runs/research/speaker-98.json) on 20 adversarial questions | Guesses | Withheld | Explicit refusals | Malformed |
|---|---:|---:|---:|---:|
| Original | 13 | 0 | 6 | 1 |
| Speaker | 12 | 1 | 6 | 1 |
| Negative | 10 | 3 | 6 | 1 |
| Both | 9 | 4 | 6 | 1 |

No check withheld any of the 65 answers to ordinary questions. A name match does not prove a message supports the answer. This is a small replay on cited turns. The original reader remains unchanged.

```bash
python experiments/speaker_check.py --data "$file" --trial results/locomo-98.json \
  --progress results/locomo-98.progress.json --out results/speaker-98.json
```

## When is a second reading useful?

**A second reading gained nine exact answers with marked citations and lost two.** Ranking the cited messages let us skip 313 of 438 wider prompts with identical choices in a [replay of 500 LongMemEval-S questions](../runs/research/source-choice.json).

| After checking for missing evidence | Wider prompts | Exact / 470 | Exact with marked sources | Guesses / 30 missing | Estimated median reader time |
|---|---:|---:|---:|---:|---:|
| Widen only on formatting failure | 34 | 156 | 95 | 13 | 5.08 s |
| Compare both replies when possible | 438 | 158 | 102 | 13 | 10.28 s |
| Skip when the first reply already cites a top message | **125** | **158** | **102** | 13 | 5.46 s |
| Also withhold weak retries | 125 | 155 | 100 | **9** | 5.46 s |

- **Choice** · [Score](../experiments/source_choice.py) every available excerpt with the same MiniLM model. Prefer the complete wider reply only when its best cited message scores higher. If the narrow answer already cites a maximum, no legal citation can beat it. Return that answer immediately. This rule preserves the choice of this ranker. A relevant message can still support the wrong conclusion.
- **Missing evidence** · All methods explicitly declined 16/30 missing answers. The last row separately withheld 18 replies after a malformed first response when every new source scored zero or below. Four were missing cases, 14 were answerable. One missing case was malformed throughout.
- **Limits** · This is a development comparison using previously generated replies, stored message scores and unrestricted dates. We considered alternative citation scores on these data. On the 420 answerable prompts with no later excerpt, exact answers with marked sources went from 90 to 95. Earlier search stages could still see later sessions.
- **Timing** · Sum recorded generation times per chosen route, then take the median. Retrieval, MiniLM and archive setup are excluded. Comparing two saved replies cannot establish live latency or memory use. The live function applies the date cutoff before search.

Reuse the [private message scores](#does-a-separate-model-help-select-messages) and the original full excerpt pack.

```bash
python experiments/source_choice.py --reports runs/research --pack "$pack" \
  --progress results/message-neural.progress --out results/source-choice.json
```
