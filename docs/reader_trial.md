# Can a stronger reader answer from the same evidence?

**141/470 normalized exact answers, up from 110/470.** The 4-bit Qwen3-4B reader fixed 57 earlier mistakes and lost 26 earlier successes. It was slower and declined more answerable questions. General memory remains open.

| Same five sessions per question | [Qwen2.5-1.5B-Instruct](../runs/overnight/focused-qa.json) | [Qwen3-4B-Instruct-2507](../runs/research/reader-4b.json) |
|---|---:|---:|
| Answer matches the reference words | 110/470 (23.4%) | 🟢 **141/470 (30.0%)** |
| Exact answer with all required sessions retrieved | 106/470 | 137/470 |
| Mean word F1 | 40.08% | 45.16% |
| Correctly declined a missing answer | 2/30 | 14/30 |
| Declined an answerable question | 2/470 | 🔴 35/470 |
| Median prompt and generation time | 1.02 s | 3.14 s |
| Peak process footprint | [2.55 GB](../runs/overnight/focused-qa.time) | [3.86 GB](../runs/research/reader-4b.time) |

LongMemEval-S has 500 questions, including 30 with no answer in the supplied history. Both runs used greedy decoding, up to 40 generated tokens, 4-bit weights and the same word-based scoring rule. The new process loaded preselected excerpts, while the earlier process also held the source dataset. Memory figures reflect those different processes. A 4M archive limits the search space. Only the selected excerpts reach the reader.

| Normalized exact answers | Qwen2.5 | Qwen3 |
|---|---:|---:|
| One session, user facts | 38/64 | 44/64 |
| One session, assistant facts | 20/56 | 30/56 |
| One session, preferences | 0/30 | 0/30 |
| Updated facts | 27/72 | 36/72 |
| Multiple sessions | 14/121 | 18/121 |
| Temporal reasoning | 11/127 | 13/127 |

**How to interpret these numbers.** Search found all required sessions in the first five for [435/470](public_qa.md#search) questions. In both reader tests, the literal reference phrase occurred in the excerpts for 213 questions. Answers can require combining facts, arithmetic or recommendations. A valid paraphrase can also fail exact matching. This is a development comparison on previously evaluated questions. The official benchmark uses a different judging protocol.

### Where did the 329 exact-match misses happen?

We paired each [answer](../runs/research/reader-4b.json) with its [own-history search result](../runs/overnight/public-qa.json) by question number. The five sessions are the ones used to select excerpts for the reader.

| Evidence in the top five | Questions | Exact matches | Misses |
|---|---:|---:|---:|
| All required sessions, reference words in the excerpts | 203 | 123 | 80 |
| All required sessions, reference words absent | 232 | 14 | 218 |
| At least one required session missing | 35 | 4 | 31 |

**298 of 329 misses occurred even when search found every required session.** Improving session retrieval alone leaves the main problem open. Excerpts can omit an important turn, and the reader can select the wrong fact or fail to combine events. Even when the normalized reference words occur together, they may be unrelated to the question. An exact-match miss can also be a correct paraphrase.

For “how many days” questions a [calendar tool](duration_trial.md) improved date arithmetic. We report the original exact-text score and a separate duration check for both methods.

The [cited reader experiment](cited_reader.md) got 144/470 exact matches. On 86 it also pointed to a marked turn in every required session. Correct refusals dropped to 1/30.

## What changed?

- The [reader experiment](../experiments/reader_trial.py) keeps the original question, date, session ranks and [prompt construction](../experiments/focused_qa.py) fixed. Only the reader checkpoint, its tokenizer and its chat template change. Neither model is retrained.
- We regenerated all 13 archives of 4,194,304 tokens and checked each archive digest against the [earlier retrieval run](../runs/overnight/public-qa.json). The input pack contains the question, date and selected text from the top five sessions inside the allowed history. It contains no expected answers, session labels or question categories.
- The inference process uses the private input pack. It generates all 500 predictions before the scorer loads the answer key. The saved report excludes generated text and conversation content. Row numbers allow a paired comparison with the earlier model.
- The [pack step](../runs/research/reader-pack.time) took 112.59 seconds and peaked at 1.95 GB. Reader timings cover chat formatting and generation, excluding retrieval and the separate pack step. Each benchmark is a single run on a shared machine.

## Repeat locally

Use the [pinned dataset](conversation_search.md#reproduce), [base environment and tokenizer](method.md#reproduce) and the [MLX 4-bit checkpoint](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/tree/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b). Keep the input pack and partial predictions private.

```bash
reader="$HOME/models/kv-rebuild/Qwen3-4B-Instruct-2507-4bit"
hf download mlx-community/Qwen3-4B-Instruct-2507-4bit \
  --revision 50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b --local-dir "$reader"
mkdir -p results
data=data/longmemeval_s.json
ranks=runs/overnight/public-qa.json
pack=results/focus.reader-pack.json
/usr/bin/time -l -o results/reader-pack.time python experiments/reader_trial.py pack \
  --data "$data" --rankings "$ranks" --pack "$pack"
/usr/bin/time -l -o results/reader-4b.time python experiments/reader_trial.py trial \
  --data "$data" --rankings "$ranks" --pack "$pack" --reader "$reader" \
  --out results/reader-4b.json
```

Repeat the trial command to resume at the last ten-question checkpoint. To try another reader, use a separate pack path and output file.
