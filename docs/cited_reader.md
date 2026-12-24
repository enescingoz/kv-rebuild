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

## Retry a malformed reply

The [retry](../experiments/bounded_citations.py) uses the same model, question, excerpts and prompt. It permits either `Unknown` or unique record numbers from the current question. After the source line and the word `Answer`, the model chooses the answer text freely. We take the first complete answer line. A reply that reaches the 80-token limit without completing that line fails.

- The [paired trial](../experiments/retry_trial.py) retries only rows whose first reply failed validation. It preserves every valid reply and every explicit abstention. The model receives no scores or labels.
- The combined report adds the retry time to the original time on each repeated row. Measurements come from separate processes. Each process has its own peak.
- The [audit](../experiments/citation_audit.py) checks that every returned source belongs to the private prompt and the selected history. It separates missing sessions, missing marked turns, available but uncited turns, and citations covering a marked turn in every required session. Multiple excerpts of one marked turn can contain different information. The audit cannot certify that an excerpt entails a reply.

Use the same variables and input files as above. On interruption, repeat the retry command unchanged. Exclude private files and checkpoints from version control.

```bash
/usr/bin/time -lo results/retry-4b.time python experiments/retry_trial.py \
  --data "$data" --rankings "$ranks" --pack "$pack" --reader "$reader" \
  --trial results/citation-4b.json --out results/retry-4b.json
for name in citation-4b retry-4b
do
  python experiments/citation_audit.py --data "$data" --rankings "$ranks" \
    --pack "$pack" --trial "results/$name.json" --baseline runs/research/reader-4b.json \
    --out "results/$name-audit.json"
done
```

For a live question, use `bounded_citations.read((model, tokenizer), records, date, question)` on the authorized excerpts from `cited_reader.select`. Check the returned status and original message spans before relying on the answer.
