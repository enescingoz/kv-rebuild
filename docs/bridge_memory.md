# Can the reader join two facts after an update?

**14 of 24 families passed all nine checks.** A family needs five correct answers with both source spans and four correct refusals. Direct extraction passed none, even allowing it to cite only the answer.

For example, two people successively look after the same garden. Each keeps a spare key in a different place. Who has the job today determines which location to give. If today's location is missing, the old location would be a bad answer.

| [First blind trial](../runs/research/bridge-blind.json) | Exact / 120 | Exact with both sources | Correct refusals / 96 | All checks / 24 |
|---|---:|---:|---:|---:|
| Best single message | 58 | — | 3 | 0 |
| Resolve current name, then look for its property | **84** | **84** | 93 | **14** |
| Supply two written subquestions | 66 | 61 | **96** | 12 |

- **Inputs** · An independent agent wrote [24 original synthetic stories](../experiments/fixtures/bridges.json). The reader received the question and up to five shuffled, dated messages. Only the last diagnostic row received subquestions. The test code and cases were fingerprinted before scoring.
- **Changes** · For each family we tested the original question, a paraphrase, reversed input order, swapped dates and exchanged values. The [join](../experiments/bridge_reader.py) got 16, 20, 16, 16 and 16 exact answers respectively. The 120 variants share 24 underlying stories.
- **Missing evidence** · Remove both assignments, remove the current property, attribute it to the assistant or move it into the future. The join correctly declined 24, 23, 23 and 23. In all three misses it selected an older assignment with a closer wording match.
- **Scoring** · The [evaluator](../experiments/bridge_trial.py) checks answer text after case and punctuation normalization. For a join it also checks both message identities, the exact connecting name and the quoted final value. A longer phrase such as “in the tool shed” fails a target of “tool shed”. Several misses were genuinely wrong names or missing links.
- **Limits** · These are short passages with the evidence already selected. No search across a large archive was required. The first reader assumes capitalized names and can overlook retractions. Its [MiniLM reader](extractive_memory.md) ran on CPU. The [process](../runs/research/bridge-blind.time) peaked at 0.18 GB. It reused scores for identical question and message pairs within each family.

## Reproduce

Follow [reader setup](extractive_memory.md#reproduce). The synthetic fixtures require no separate dataset.

```bash
mkdir -p results
PYTHONPATH=experiments python -m unittest test_bridge_reader
/usr/bin/time -lo results/bridge-blind.time python experiments/bridge_trial.py \
  --reader "$SPAN_MODEL" --out results/bridge-blind.json
```
