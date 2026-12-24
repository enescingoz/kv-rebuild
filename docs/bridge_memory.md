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

## Do the fixes carry over to new stories?

The [revised reader](../experiments/current_link.py) resolves a personal assignment before looking for the current value. It recognizes some usernames and quoted names, checks for retractions and shortens selected location phrases. We kept the original nine checks and added five more controls.

| Test | Exact answers | Exact with both sources | Correct refusals | Passed all original checks |
|---|---:|---:|---:|---:|
| [Revised on the 24 development stories](../runs/research/link-dev.json) | 116/120 | 116/120 | 96/96 | 21/24 |
| [Single message on 40 fresh stories](../runs/research/link-fresh.json) | 49/200 | — | 0/160 | 0/40 |
| Original join, fresh | 119/200 | 111/200 | **160/160** | 16/40 |
| Revised join, fresh | **135/200** | **131/200** | 154/160 | **19/40** |

- We froze the code before opening the [second agent-written set](../experiments/fixtures/bridges2.json). The new stories include multiword names, lowercase handles and more confusing alternatives. These small synthetic sets do not estimate accuracy on real users.
- **Fresh control cases** · The revised reader refused 38/40 simultaneous conflicting assignments, 38/40 withdrawals and 38/40 canceled details. Moving the withdrawal into the future or attributing it to an assistant left all 40 responses and their sources unchanged in each test. An unchanged refusal counts as stable.
- **Remaining errors** · Two lowercase names were missed. Each caused three stale answers when the current detail was inaccessible. Shortening locations also removed useful words. The original and revised readers remain available for comparison.
- **Cost** · The [development run](../runs/research/link-dev.time) took 25 seconds. The [fresh run](../runs/research/link-fresh.time) took 41 seconds and peaked at 0.18 GB. Times include all three readers and use the same per-family score cache as above.

```bash
PYTHONPATH=experiments python -m unittest test_current_link
/usr/bin/time -lo results/link-dev.time python experiments/link_trial.py \
  --reader "$SPAN_MODEL" --out results/link-dev.json
/usr/bin/time -lo results/link-fresh.time python experiments/link_trial.py \
  --fresh --reader "$SPAN_MODEL" --out results/link-fresh.json
```
