# Can we trace a memory answer to its original messages?

A search hit identifies a conversation. The [cited reader](../experiments/cited_reader.py) can return individual excerpts with their speaker, date and positions in the lossless token archive.

## What do the checks prove?

| Check | What it establishes |
|---|---|
| Archive round trip | The text shown to the reader can be recovered at the reported token range. |
| Valid citation | The model selected an excerpt within the five authorized search results. |
| Session coverage | Its citations include every session required by the benchmark. |
| Turn coverage | In each required session, the reader cited at least one turn marked as evidence. |
| Normalized exact answer | The words and numbers match the reference under the [existing scorer](public_qa.md). |

A citation can point to a real message that fails to support the answer. A partial excerpt can omit crucial words in the same marked turn. We measure each condition separately. LongMemEval-S uses a different official answer judge.

## Where did the excerpts come from?

- **15,225 verified excerpts across 500 questions.** The [pack step](../experiments/citation_pack.py) regenerated 13 archives of 4,194,304 tokens, compared their digests to the [original rankings](../runs/overnight/public-qa.json) and recovered each excerpt from its original token range. This [took 335 s and peaked at 1.96 GB](../runs/research/citation-pack.time) on a shared M5 MacBook Air.
- **Scope.** We use the same top five sessions within each question's own history as the [4B reader trial](reader_trial.md). Original message boundaries and speaker fields identify each turn. A speaker name inside a message cannot change its assigned role.
- **Unicode.** Qwen's tokenizer applies NFC normalization. One message in the last archive changed character length. We now check the normalized message against the decoded tape and validate its token offsets. This preserves the IDs, including when the original spelling used a decomposed accent.
- **Selection.** Each retrieved session contributes up to 2,800 user characters. For questions about previous replies, the first two hits may also contribute up to 3,000 assistant characters each. Excerpts are limited to 800 characters each and ordered by time.
- **Inference.** The private pack includes no gold answers, question types or evidence labels. The model receives numbered text, dates, speaker roles and a question. It can cite only those numbers. Unknown answers and malformed replies are counted separately.
- **Scoring.** The [trial](../experiments/citation_trial.py) generates all predictions before reading the answer key. It checks source membership and speaker identity, then reports only offsets, counts, measurements and scores. It never publishes conversation text or model replies.

## Reproduce

Use the [pinned dataset](conversation_search.md#reproduce) and [local model setup](reader_trial.md#repeat-locally). The pack and partial predictions contain private text. Keep them in the ignored results directory. Repeat the second command after an interruption to resume with identical inputs.

```bash
mkdir -p results
data=data/longmemeval_s.json
ranks=runs/overnight/public-qa.json
pack=results/citations.reader-pack.json
reader="$HOME/models/kv-rebuild/Qwen3-4B-Instruct-2507-4bit"
/usr/bin/time -lo results/citation-pack.time python experiments/citation_pack.py \
  --data "$data" --rankings "$ranks" --pack "$pack"
/usr/bin/time -lo results/citation-4b.time python experiments/citation_trial.py \
  --data "$data" --rankings "$ranks" --pack "$pack" --reader "$reader" \
  --out results/citation-4b.json
```
