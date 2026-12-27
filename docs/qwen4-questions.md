# Can Qwen4 answer from ordinary records?

The station test uses distinct colors and station names. This test asks about routine train numbers in the same log. We froze the questions, source offsets and scoring keys before running the reader.

## 524,288 tokens

**11/14 correct answers.** The standard Qwen4 continuation and KV Rebuild agreed on all 63 predictions, including stops. Both gave three wrong cities. The cache layout preserved those predictions.

| Question | Correct |
| --- | ---: |
| Departure or destination for a train number | 7/10 |
| Arrival cities for two trains in order | 1/1 |
| Recognize missing services | 2/2 |
| Find a service color from the station | 1/1 |

[Answers](../runs/qwen4/524288/cases/query.json) · [Reference](../runs/qwen4/524288/cases/reference.json) · [Scores](../runs/qwen4/524288/cases/scores.json) · [Archive audit](../runs/qwen4/524288/cases/audit.json)

These 14 questions measure recall on one synthetic log. The prefix verifier ran concurrently. Use the separate [timing runs](qwen4-readers.md) for speed.

## What we asked

- [131,072 tokens](../runs/qwen4/probes/131072.json) · [524,288 tokens](../runs/qwen4/probes/524288.json) · [1,000,000 tokens](../runs/qwen4/probes/1000000.json)
- **10 single records** · Pick unique train numbers at intervals from 0.1% to 99.5% of the log by character position. Alternate between departure and destination.
- **4 controls** · Ask for two cities in order, two missing services and the color of a train given its station.
- **Scoring** · Match the entire answer after folding case, whitespace and surrounding bold markup. Require a stop within 12 predictions. A separate 80-token writing prompt measures speed only.
- **Equivalence** · Verify every generated prediction, including stops, against a reader with full KV. A shared error counts as a match for the implementation and a miss for recall.

## Reproduce

Use the [same model, environment and saved prefix](qwen4.md#repeat-on-apple-silicon). The question file contains only the prompts, prefix length and token digest. The model reads no record offsets or gold answers.

```bash
export PYTHONPATH=experiments
N=524288
P="$R/probes-$N"
mkdir -p "$P"
python -m qwen4_lowram.probes --model "$M" --at "$N" \
  --questions "$P/questions.json" --output "$P/key.json"
cmp "runs/qwen4/probes/$N.json" "$P/key.json"
python -m qwen4_lowram.query --model "$M" --root "$R" --at "$N" \
  --question-file "$P/questions.json" --workers 4 --limit 12 --output "$P/query.json"
python -m qwen4_lowram.reference --model "$M" --root "$R" \
  --verify "$P/query.json" --output "$P/reference.json"
python -m qwen4_lowram.audit --root "$R" --query "$P/query.json" \
  --reference "$P/reference.json" --output "$P/audit.json"
python -m qwen4_lowram.probes --model "$M" --at "$N" \
  --query "$P/query.json" --reference "$P/reference.json" --output "$P/scores.json"
```
