# Finding a passage from a paraphrase

**61 of 64 questions found the right passage (95.3%).** Two pointed to the wrong sentence and one was ambiguous. Qwen answered **60/64** correctly from restored local KV. Search accuracy, state recovery and answer accuracy measure different things.

[Search results](../runs/overnight/semantic-stream.json) · [Reference](../runs/overnight/semantic-reference.json) · [How local replay works](method.md#why-a-seek-works)

## How the test worked

1. Insert synthetic assignment notes among 4,194,304 Python tokens. Pair similar topics, such as runway lighting and runway resurfacing.
2. Ask who holds a role using different words. The two question templates reuse an [earlier test set](../experiments/alias_replication.py). The target and question share no English words.
3. Rank subjects with BGE-small and Qwen3-Reranker. Pass only the selected token range to [replay](../experiments/rewind.py).
4. Compare the recovered state and 16 predictions with a separate uninterrupted local run. Open the reference after generation.

| [Same 61 locations](../runs/overnight/semantic-stream.json) | Reread opening tokens and sentence | Restore local KV |
|---|---:|---:|
| Starting KV matched | 0/61 | 🟢 61/61 |
| Greedy IDs matched at the same generation step | 109/976 | 🟢 976/976 |
| All 16 score vectors matched | 0/61 | 🟢 61/61 |

Given the right offsets, replay recovered **64/64** states, including the three search misses. On the 63 unique hits, including the two wrong ones, median time through 16 predictions was **1.59 s** with replay and **0.95 s** with rereading. The [streamed search run](../runs/overnight/semantic-stream.time) peaked at **4.31 GB** with the index and models.

<details>
<summary>Did restoring KV help answer the questions?</summary>

The [original challenge](../runs/dev/alias-challenge.json) and [replication](../runs/dev/alias-replication.json) tested the search step. The [development fixtures](../runs/dev/alias-development.json) helped choose the ranking method. A [changed-fact control](../runs/dev/changed-events.json) swapped assignments or places to check whether the answers followed the edited evidence.

These [paired controls](../runs/overnight/semantic-controls.json) used the same search results and scored the first name in each reply. Rereading all visible IDs answered 120/128 correctly, compared with 121/128 after restoring the full local state.

| Same question and decoder, different context | Replication | Original challenge | Median time on replication |
|---|---:|---:|---:|
| No evidence | 0/64 | 0/64 | 0.59 s |
| First four tokens and bare note, reread | 40/64 | 38/64 | 0.66 s |
| Same, with the comment prefix | 53/64 | 56/64 | 0.65 s |
| All visible IDs reread in one pass | 60/64 | 60/64 | 0.64 s |
| Compacted historical KV | 54/64 | 58/64 | 1.31 s |
| Complete historical local KV | 60/64 | 61/64 | 1.21 s |

</details>

## Reproduce the 4M experiment

Complete the [Apple Silicon setup](method.md#reproduce). The search models below are additional downloads.

```bash
models="$HOME/models/kv-rebuild"
hf download BAAI/bge-small-en-v1.5 --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a \
  --include model.safetensors tokenizer.json --local-dir "$models/dense"
hf download Qwen/Qwen3-Reranker-0.6B --revision e61197ed45024b0ed8a2d74b80b4d909f1255473 \
  --local-dir "$models/reranker"

python experiments/rewind_reference.py --out results/semantic-reference.json
/usr/bin/time -l python experiments/rewind_trial.py --dense "$models/dense" \
  --reranker "$models/reranker" --reference results/semantic-reference.json \
  --stream-ranker --out results/semantic-stream.json
```

Use `python experiments/rewind_controls.py --dense "$models/dense" --reranker "$models/reranker" --out results/semantic-controls.json` to compare the six answer methods.

## Conversation control

A separate [conversation run](../experiments/live_conversation.py) used a prepared 4M archive and 39 single-session questions. The [index build](../runs/overnight/live-pack.time) peaked at 1.95 GB. The top session contained the required evidence for 38. We checked the generated tokens against a previous run without grading them as answers.

<details>
<summary>View both runs and 13 independent state checks</summary>

| First 4M archive | [First run](../runs/overnight/live-query.json) | [Repeat using the API](../runs/overnight/live-api.json) |
|---|---:|---:|
| Same session as the earlier search | 39/39 | 39/39 |
| Same state and predictions as the saved search run | 39/39 | 39/39 |
| All required evidence in the selected session | 38/39 | 38/39 |
| Median search | 0.95 s | 0.98 s |
| Median through rewind | 1.38 s | 1.41 s |
| Median through four predictions | 1.51 s | 1.52 s |
| Peak process footprint | [4.12 GB](../runs/overnight/live-query.time) | [4.11 GB](../runs/overnight/live-api.time) |

A wider [500-branch run](../runs/overnight/conversation-rewind.json) compared the first branch in each of 13 groups against an independent local replay.

| Compared with 13 independent local runs | Reread visible IDs | Restore local KV |
|---|---:|---:|
| Same starting KV | 0/13 | 🟢 13/13 |
| Same four greedy IDs | 10/13 | 🟢 13/13 |
| Same complete score sequences | 0/13 | 🟢 13/13 |

[Original conversation protocol](https://github.com/enescingoz/kv-rebuild/blob/153b7a2621dc85942a43f899873cfa6dafefa942/docs/public_qa.md)

</details>
