# When one fact disappears, does the answer change?

**21/64 pairs passed with the best of four rules.** The reader had to give the right answer with sufficient evidence and decline the same question when evidence was missing. With ordinary decoding it passed **17/64**.

| Same 64 questions, each asked twice | Exact when supported ↑ | Guesses when evidence was missing ↓ | Both right ↑ |
|---|---:|---:|---:|
| Direct answer | 35 | 29 | 17 |
| Require “enough” | 32 | 18 | 19 |
| Require “enough” and reject “missing” | 31 | 17 | 18 |
| Compare both scores | **34** | 21 | **21** |

- **Tradeoff** · Comparing scores gained five pairs and lost one. It passed 13/32 SQuAD pairs and 8/32 HotpotQA or 2Wiki pairs. These small samples helped us compare rules. We kept the main reader unchanged.
- **Scoring** · An answer must match an accepted reference under [local normalization](../experiments/memory_qa.py). A guess is an attempted answer to the insufficient version. Direct decoding produced 27 explicit refusals and eight invalid replies there. A rejected prompt counts as a refusal even if its unused answer was invalid. An invalid reply by itself fails.
- **Scope** · This isolates the reader on [paired evidence from PFaithBench](https://arxiv.org/abs/2610.07894). The dataset provides both contexts. We did no archive search or training and used our own scoring. These results cannot establish long-term recall.
- **Cost** · With Qwen3-4B-Instruct-2507 at 4 bits the [median time](../runs/research/pfaith-gpu.json) was **1.42 s** for both decisions and a short answer per context. [Process peak](../runs/research/pfaith-gpu.time) was **3.50 GB** on a shared MacBook Air.

## How to repeat

The [sampler](../experiments/probe_pairs.py) orders pair IDs by SHA-256 with a fixed prefix and takes the first 32 per group. It passes only the question and its evidence into the [reader](../experiments/evidence_probe.py), without the dataset labels. Each context gets an independent cache. The three branches share the common prompt and discard each decision suffix before the next branch.

Each decision uses the logit of Yes minus the logit of No. The first asks whether the supplied material is enough. The second asks whether anything is missing. The rules accept an answer when the first score is positive, when the first is positive and the second negative, or when the first exceeds the second. The experiment always generates a direct answer to make comparisons possible.

Use the [same reader](reader_trial.md) and the [pinned data](https://github.com/tmlr-group/PFaithBench/tree/966238e32c9e1fd92177577a6a289eb214b25904/data/manual_verified_parquet). Keep inputs and `*.progress.json` private. Only the aggregate file and timing log belong in the results.

```bash
python -m pip install duckdb==1.4.4
data="$HOME/datasets/pfaith"
mkdir -p "$data"
base=https://raw.githubusercontent.com/tmlr-group/PFaithBench/966238e32c9e1fd92177577a6a289eb214b25904/data/manual_verified_parquet
for group in squad hotpotqa_2wiki; do
  for kind in sufficient insufficient; do
    file="${group}_${kind}.parquet"
    curl -fsSL "$base/$file" -o "$data/$file"
  done
done
/usr/bin/time -lo results/pfaith-gpu.time python experiments/probe_pairs.py \
  --folder "$data" --reader "$reader" --pairs 32 --out results/pfaith-gpu.json
```
