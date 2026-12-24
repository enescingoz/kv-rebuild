# When should the reader quote a message or decline?

**A stricter reader refused 25 of 30 missing facts. It got 71 of 429 eligible answers exactly right.** Quoting a source prevents invented wording but can still retrieve the wrong fact.

## LongMemEval-S on CPU

The [reader](../experiments/span_reader.py) uses [deepset’s MiniLM question-answering checkpoint](https://huggingface.co/deepset/minilm-uncased-squad2). It scores the start and end of a phrase in one message at a time. We keep the exact substring, including the original case and spelling. Each candidate is limited to 30 WordPieces. The margin is the candidate's start and end score minus the score of selecting the special no-answer position twice.

| [Decision rule](../runs/research/span-trial.json) | Attempted / 429 | Exact / 429 | Exact with all marked sources | Refused / 30 missing |
|---|---:|---:|---:|---:|
| First excerpt, positive margin | 193 | 55 | 38 | 25 |
| Best of five, positive margin | 269 | 76 | 46 | 19 |
| Best of five, margin above 5 | 209 | 71 | 42 | 25 |
| Two distinct turns agree, both positive | 65 | 17 | 6 | 30 |

- **Inputs.** We used the [strict time cutoff](time_memory.md) and the five excerpts with greatest word overlap in the existing pack. The 429 questions had all required sessions available by the stated time. The 41 additional questions requiring later messages are separate. With the stricter margin, the reader attempted two of those, got neither exact, declined 33 and lacked sufficient history for six.
- **Tradeoff.** Raising the margin cut 60 attempts, including five exact answers. Agreement eliminated guesses on the 30 missing cases but also declined 364 eligible questions. Two turns can repeat the same mistake.
- **Scoring.** We froze decisions before consulting annotations. The exact score ignores case and most punctuation. A marked source means the cited turn is annotated in a required session. A match with every marked source still cannot certify the answer's meaning. The 500 questions are development data.
- **Runtime.** The [single process](../runs/research/span-trial.time) evaluated 2,470 question–excerpt pairs in 398.09 seconds including setup and scoring. It peaked at 0.51 GB. Median reader time per nonempty question was 0.71 seconds across five excerpts. All four rules share those scores. Retrieval and pack preparation are separate.
- **Control.** The [optional numerical test](../experiments/test_span_reader.py) compares padded and individual FP32 predictions against a NumPy FP64 calculation on two original messages, with absolute tolerance 0.0002. It checks both selected offsets. This test uses a separate model from the Qwen attention experiments.

## Reproduce

Prepare the [time-limited pack](time_memory.md) first. Download the original model files outside the repository. The reader checks the [weight file](https://huggingface.co/deepset/minilm-uncased-squad2/blob/main/model.safetensors) and vocabulary digests. Only aggregate results and fingerprints go into the published report. Keep the pack and progress files private.

```bash
export SPAN_MODEL="$HOME/models/kv-rebuild/minilm-uncased-squad2"
hf download deepset/minilm-uncased-squad2 config.json vocab.txt model.safetensors --local-dir "$SPAN_MODEL"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
PYTHONPATH=experiments python -m unittest test_span_reader
/usr/bin/time -lo results/span-trial.time python experiments/span_trial.py \
  --reader "$SPAN_MODEL" --data data/longmemeval_s.json \
  --pack results/strict.reader-pack.json --manifest results/strict-pack.json \
  --out results/span-trial.json
```

## How many answers can one quote recover?

**251 of 429 eligible reference answers** occur as consecutive normalized words or numbers in a single message anywhere in the visible history. Only **165** occur in the five excerpts sent to the reader. Copying one whole phrase cannot reach exact match on the other 264 with those inputs.

| [Eligible questions](../runs/research/quote-coverage.json) | Questions | Anywhere | In a marked turn of a required session | In top five | Marked and in top five |
|---|---:|---:|---:|---:|---:|
| Single user session | 64 | 57 | 56 | 55 | 54 |
| Single assistant session | 56 | 34 | 33 | 32 | 27 |
| Knowledge updates | 71 | 63 | 53 | 55 | 52 |
| Multiple sessions | 121 | 69 | 10 | 12 | 6 |
| Temporal reasoning | 87 | 28 | 20 | 11 | 8 |
| Preferences | 30 | 0 | 0 | 0 | 0 |
| **Total** | **429** | **251** | **172** | **165** | **147** |

- **Why check this?** A count like “3” may appear by coincidence. Finding it in a message cannot establish that three relevant events occurred. Preference questions can require a new recommendation, even when all the necessary evidence is present.
- **Scope** · The [diagnostic](../experiments/quote_coverage.py) uses labels only for scoring, with a frozen retrieval pack. It never joins neighboring turns. The exact metric keeps numbers, negations and articles, ignores case and most punctuation, and tests whole units. It allows spans longer than the reader's 30 WordPieces. A paraphrase may be correct even when it fails exact match.
- **Cost** · The [CPU run](../runs/research/quote-coverage.time) took 20 seconds and peaked at 0.37 GB. It generated no predictions.

```bash
/usr/bin/time -lo results/quote-coverage.time python experiments/quote_coverage.py \
  --data data/longmemeval_s.json --pack results/strict.reader-pack.json \
  --manifest results/strict-pack.json --out results/quote-coverage.json
```
