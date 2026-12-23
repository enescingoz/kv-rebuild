# Matching responsibilities with no words in common

**60/64 questions answered with the right supporting passage** in a fresh [4M-token challenge](../experiments/alias_challenge.py). The strongest evidence here comes from subjects that were kept separate while we designed the matching rule.

| [First blind test](../runs/dev/alias-challenge.json) | Event reader | With a second ranking pass |
|---|---:|---:|
| Correct answer and evidence | 48/64 | **60/64** |
| Abstained | 10 | 0 |
| Wrong answer or missing evidence | 6 | 4 |
| Median time per question | 56 ms | 375 ms |
| 95th percentile | 250 ms | 674 ms |

- **Design.** Each subject has a close competitor with different personnel. Both get the same eight types of records among ordinary Python comments. Questions ask for a manager or deputy using a description. No alphabetic word in the question occurs in the required sentence, even ignoring case.
- **Protocol.** One agent authored the challenge independently. We froze both solvers and the fixture before the first evaluation. The two methods use the same archive and index, and alternate which runs first. The [evaluator](../experiments/eval_roles.py) checks both the name and half-open token range.
- **Outcomes.** Fourteen previous misses became correct. Two previous successes became wrong. For example, the second pass chose the wrong film production task when asked about replacing a movie's spoken dialogue. These are related pairs of synthetic questions with a shared grammar.
- **Memory.** 2,940,262 archive bytes + 143,324 index bytes. The [paired process](../runs/dev/alias-challenge.time) peaked at 2.23 GB with weights, fixture setup and both readers. Timings include retrieval and answer extraction with the models loaded, under concurrent GPU use.

## What changed?

The [first reader](event_memory.md) uses an embedding for a new subject, then retrieves the original span. The [second reader](../experiments/ranked_roles.py) first isolates the role from the rest of the question. That keeps words like “before” and “where” inside the description from accidentally changing the operation.

1. Find the eight nearest subjects with the requested role using BGE-small. Skip the second model for exact matches. Abstain if the highest cosine is below 0.65.
2. Score the description against each candidate name using [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B). It sees subject names alone, without personnel, source positions or answers.
3. Add the yes-minus-no logit difference to 25 times the cosine. Abstain on a gap below 0.25. Reopen the winning span and read the person from the original text.

We used the older development, test and changed-fact fixtures when choosing this rule and its weights. Scores from rerunning those questions measure fit to development data. The separate 64-question test above is the first measurement on the new topics. This is an event-log reader with a fixed set of supported relations. KV reconstruction is a separate experiment.

## Reproduce

Use the [Qwen tokenizer and BGE-small setup](history.md#reproduce-locally).

```bash
mkdir -p results
models="$HOME/models/kv-rebuild"
hf download Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 \
  --local-dir "$models/reranker"
python experiments/eval_roles.py --dense "$models/dense" --reranker "$models/reranker" \
  --out results/alias-challenge.json
```

The original solver and fixture hashes are preserved in commit `024360a` for the first challenge and `4d13539` for the replication. The generators subsequently moved to a shared implementation. For the earlier four archives, add `--set development` and choose a different output path.

## A second blind test

We tried reversing the comparison on the first challenge after seeing its labels. That made the first challenge development data for this extension. We froze the new rule before running it on [64 different descriptions](../experiments/alias_replication.py), each with a new close competitor. The original one-way method is evaluated on both sets.

| [Second test only](../runs/dev/alias-replication.json) | Correct with all evidence | Abstentions | Median / p95 |
|---|---:|---:|---:|
| Event reader | 45/64 | 8 | 36 / 157 ms |
| One-way ranking | 56/64 | 2 | 286 / 458 ms |
| **Two-way ranking** | **61/64 (95.3%)** | 1 | 535 / 841 ms |

The second pass scores the subject as a name for the description, then scores the description as a definition of the subject. Add both logit differences to the same cosine term. This uses the same eight candidates, model and index. Compared with one-way ranking it fixed six errors and introduced one. Two answers were wrong and one was withheld. The topics concerned stage scenery, runway surfaces and audio dynamics.

The archive and index used **3.08 MB**. The [three-way comparison](../runs/dev/alias-replication.time) peaked at 2.30 GB for the process. Warm timings under shared load include both scoring directions and the final passage read. One more error would lower this result below 95%. It is a small synthetic test of a single task family.

```bash
python experiments/eval_roles.py --dense "$models/dense" --reranker "$models/reranker" \
  --set replication --out results/alias-replication.json
```

The [older questions](../runs/dev/alias-development.json) all passed with the one-way method after calibration. Keep those results separate from both blind tests.
