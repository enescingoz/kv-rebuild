# Finding a session and answering a question are different tests

**461/470** answerable questions had every required session in the top ten within the right history. On the same top five sessions, [changing readers](reader_trial.md) raised normalized exact answers from **110/470** to **141/470**. A high search score can coexist with unreliable answers.

These are development runs on the [LongMemEval-S cleaned release](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f). The original [benchmark](https://github.com/xiaowu0162/LongMemEval) uses a different evaluation protocol. We made no external calls to judge outputs. The figures below are local diagnostics and should not be compared to official answer scores.

## Search

All 13 archives had 4,194,304 tokens. We verified every token against the source IDs. Their digests and every baseline rank matched the [earlier retrieval experiment](conversation_search.md). The mixed test deliberately removes history boundaries between simulated users. It can contain ambiguous questions or duplicate sessions.

| All required sessions retrieved | Earlier combination | With reranking | Gained / lost |
|---|---:|---:|---:|
| Own history, top 5 | 432/470 | **435/470** (92.6%) | 11 / 8 |
| Own history, top 10 | 455/470 | **461/470** (98.1%) | 8 / 2 |
| Mixed 4M, top 5 | 266/470 | **304/470** (64.7%) | 44 / 6 |
| Mixed 4M, top 10 | 322/470 | **345/470** (73.4%) | 26 / 3 |

- BGE and BM25 shortlist 16 sessions per search scope. The second pass scores excerpts with Qwen3-Reranker-0.6B, then adds reciprocal scores from the initial and second ranks. Each score is `1 / (5 + zero_based_rank)`. The rest of the list stays in place.
- Excerpts use query words weighted by inverse session frequency across the archive. We favor user statements, select up to 1,550 characters per session and restore message order. The index uses dates, roles and text. No answer labels enter the ranking functions.
- The [two-scope run](../runs/overnight/public-qa.json) took a median 3.01 s to search both scopes and load excerpts for both. It [peaked at 4.11 GB](../runs/overnight/public-qa.time). The earlier first-pass index alone ranked in about 21 ms. The timings cover different work.

## What does a conversation archive cost?

Across 13 inputs of 4,194,304 tokens each, the **token archive alone** was 4.93–4.96 MB. The optional search index was 6.18–6.39 MB. With 2.64 MB of logical local KV, their combined median was **13.82 MB**. Without an index, archive plus active KV ranged from **7.57–7.60 MB**. These are stored and logical sizes, excluding models and runtime memory. The 5.57 MB result on Python source does not transfer to these inputs.

## Live search, rewind and inference

**4.12 GB peak · 1.51 s median to four predictions.** The [live process](../experiments/live_conversation.py) loaded a prepared 4M archive and index, the embedding model, a streamed reranker and BF16 Qwen. It searched the user's own history, reopened the top session's local state, appended the question and generated four tokens. It opened the previous ranking and prediction files only after finishing the last query.

| First 4M archive | [First run](../runs/overnight/live-query.json) | [Repeat using the API](../runs/overnight/live-api.json) |
|---|---:|---:|
| Same session as the earlier search | 39/39 | 39/39 |
| Same state and predictions as the saved search run | 39/39 | 39/39 |
| All required evidence in the selected session | 38/39 | 38/39 |
| Median search | 0.95 s | 0.98 s |
| Median through rewind | 1.38 s | 1.41 s |
| Median through four predictions | 1.51 s | 1.52 s |
| Peak process footprint | [4.12 GB](../runs/overnight/live-query.time) | [4.11 GB](../runs/overnight/live-api.time) |

The first archive contains **only single-session user questions**. The 38/39 measures evidence retrieval on this narrow sample. We did not grade the four-token continuations as answers. Across the entire benchmark, only 156/470 answerable questions had all required evidence in one top result. Timing starts after model loading and index preparation. The separate [index build](../runs/overnight/live-pack.time) peaked at 1.95 GB.

### Use the restored state

The [live runner](../experiments/live_conversation.py) shows how to load `model`, `tok` and a `ConversationReader` called `search`. With those objects ready, choose the caller's allowed session range `[lo, hi)`. The returned session number is relative to that range.

```python
from experiment import encode
from rewind import resume_conversation

hit = resume_conversation(model, search, question, lo, hi)
prompt = encode(tok, "user: " + question + "\nassistant:")
fork = hit.cursor.consume(model, prompt)
tokens = [token for token, _ in fork.greedy(model, 4)]
print(hit.session, tok.decode(tokens))
```

The top-ranked session is a candidate. Verify the passage before relying on it. This branch starts at the end of one session. It cannot combine evidence from several sessions on demand.

## Can the model resume where search points?

The [session replay test](../runs/overnight/conversation-rewind.json) took each of the 500 top-ranked sessions from the saved search run. We reset Qwen's local attention at the start of each user's history. At the end of the selected session we restored the local state, appended the question and generated four tokens. This is a state check, separate from grading answers.

- All 500 branches ran, 494 inside a block. With ranks, model and tape ready, median rewind was **568 ms** and median through four predictions was **719 ms**. The [benchmark process](../runs/overnight/conversation-rewind.time) peaked at **5.17 GB**, including the full dataset in memory.
- We independently replayed the first case in each of the 13 pools from the start of its history. The 13 references covered a combined 826,386 original positions through the requested endpoints. **13/13** matched by digest, including start KV, hidden states, 52 greedy token IDs and 7,900,672 BF16 logits. The other 487 branches have no independent reference.

| Compared with 13 independent local runs | Reread visible IDs | Restore local KV |
|---|---:|---:|
| Same starting KV | 0/13 | 🟢 13/13 |
| Same four greedy IDs | 10/13 | 🟢 13/13 |
| Same complete score sequences | 0/13 | 🟢 13/13 |

The scoped [resume routine](../experiments/rewind.py) receives explicit boundaries. It does not authenticate users.

## Reading the top five within the right history

| 4-bit Qwen2.5-1.5B-Instruct | Exact words | Contains reference | Mean token F1 | Abstained correctly | False abstentions |
|---|---:|---:|---:|---:|---:|
| Baseline ranks, short excerpts | 34/470 | 139/470 | 26.2% | 1/30 | 5/470 |
| Reranked, short excerpts | 36/470 | 139/470 | 26.8% | 3/30 | 4/470 |
| [Reranked, longer user turns and examples](../runs/overnight/focused-qa.json) | **110/470** | 132/470 | **40.1%** | 2/30 | 2/470 |

The last row changes both the selected text and prompt. It keeps up to 2,800 characters of user messages per session and includes excerpts from assistant turns for some questions. It adds short, invented formatting examples. The reader has access to the question, current date and archived passages. Only the original search ranks are reused. We designed this follow-up after inspecting aggregate results on this dataset. It is a paired development comparison.

- All 500 questions ran in each condition. We measure text overlap on the 470 answerable items. We count a reply of “Unknown” as abstention on the 30 missing-answer items.
- Exact words require the same lowercased sequence of words and numbers, retaining signs and percent symbols. F1 measures overlap with word multiplicities. A longer sentence containing the reference can fail exact match. Conversely, a wrong answer can contain the reference. These scores cannot establish semantic accuracy.
- In the last row, the reference appeared literally in **213/470** input excerpts. **106/470** replies matched exactly with all required sessions retrieved. Preferences had **0/30** exact answers and temporal reasoning **11/127**. Reference answers can be long or require calculation.
- Reading and generating from saved ranks took a median **1.02 s** in the [focused reader](../experiments/focused_qa.py). This excludes search and index construction. [Peak process memory was 2.55 GB](../runs/overnight/focused-qa.time). These readers operate on retrieved text and do not use KV replay.

## Where does the reader lose exact matches?

Of the **360** answers without an exact match, **329** already had all labeled sessions in the top five. Of those, 111 even contained the reference words in the selected excerpts. The remaining 218 may need reasoning or different excerpt selection. These counts cannot distinguish a wrong answer from a semantically valid paraphrase. Three of the 470 questions require six distinct sessions, so five results can never cover every case.

### What if we give the same reader only the right sessions?

We [varied session selection](../experiments/evidence_scope.py) with the same focus rules, prompt and decoder. The first condition ran all 500 questions before the diagnostic used any labeled session IDs. That diagnostic gets the list of supporting sessions, with no answer text or special markings in the prompt. Scoring still uses the original reference after generation.

| Sessions supplied | Exact words | Mean word F1 | Missing answers refused |
|---|---:|---:|---:|
| Top one | 101/470 | 38.0% | 0/30 |
| Top five | 110/470 | 40.1% | 2/30 |
| [Labeled sessions only](../runs/overnight/evidence-scope.json), diagnostic | 131/470 | 45.9% | Excluded |

In the labeled condition, 34 previously missed answers matched and 13 previously correct matches disappeared. Exact matches remained **0/30** for preferences and **13/127** for temporal reasoning. This is a check of the reader and excerpt selection, not a deployable retrieval result or a ceiling on semantic accuracy. The two additional conditions regenerate the selected text from the pinned input with the same tokenizer.

## Can we avoid unsupported answers?

We regenerated the focused reader's replies and applied two fixed checks before grading. All 500 original string grades reproduced. A refusal on an answerable question counts as zero. An exact text match can still be a lucky guess.

| [Answer rule](../runs/overnight/answer-support.json) | Answerable questions attempted | Exact matches kept | Missing answers refused |
|---|---:|---:|---:|
| Reader alone | 468/470 | 110 | 2/30 |
| Require the proposed words in the evidence | 251/470 | 95 | 17/30 |
| Require a positive verifier score | 89/470 | 35 | 29/30 |
| Require both | 69/470 | 34 | 29/30 |

The [verifier](../experiments/answer_support.py) uses Qwen3-Reranker-0.6B to judge the question and proposed answer against the same excerpts. It accepts only a higher logit for yes than no. Its strong refusal score comes at a high cost in answer coverage. The word check also rejects legitimate answers that require arithmetic or paraphrasing. Neither filter guarantees factual correctness.

## Reproduce

Use [the dataset](conversation_search.md#reproduce), [the encoder and reader](history.md#reproduce-locally) and [the reranker](role_search.md#reproduce). Keep the raw dataset and generated live directory local. It contains the input requests, compressed sessions and index. Reports store row indices, ranks, timings and derived scores without conversation or answer text.

```bash
models="$HOME/models/kv-rebuild"
data=data/longmemeval_s.json
mkdir -p results
python experiments/longmemeval_qa.py --data "$data" --dense "$models/dense" \
  --reranker "$models/reranker" --reader "$models/instruct" --out results/public-qa.json
python experiments/conversation_rewind.py --data "$data" --rankings results/public-qa.json \
  --out results/conversation-rewind.json
python experiments/live_conversation.py pack --data "$data" --dense "$models/dense" \
  --directory results/live
/usr/bin/time -l -o results/live-api.time python experiments/live_conversation.py query --directory results/live \
  --dense "$models/dense" --reranker "$models/reranker" --rankings results/public-qa.json \
  --reference results/conversation-rewind.json --out results/live-api.json
python experiments/focused_qa.py --data "$data" --reader "$models/instruct" \
  --rankings results/public-qa.json --out results/focused-qa.json
python experiments/evidence_scope.py --data "$data" --reader "$models/instruct" \
  --rankings results/public-qa.json --out results/evidence-scope.json
python experiments/answer_support.py --data "$data" --reader "$models/instruct" \
  --reranker "$models/reranker" --rankings results/public-qa.json --out results/answer-support.json
```
