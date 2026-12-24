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
