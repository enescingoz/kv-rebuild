# Which facts changed, and when?

**45 of 48 answers matched and cited every required passage** in a 4,194,304-token archive. The [earlier reader](history.md) used focused passages and Qwen. Here, a small encoder matches responsibilities and explicit rules resolve changes and follow links.

| Same 28,299 comment candidates | [Focused reader](../runs/dev/comments.json) | [Event reader](../runs/dev/events-test.json) |
|---|---:|---:|
| Reworded responsibilities | 9/16 | 13/16 |
| Current or previous contact | 12/16 | 16/16 |
| Link a subject to a team and then a city | 14/16 | 16/16 |
| **Correct with all evidence** | **35/48** | **45/48** |
| Archive and serialized index | 17.03 MB | 3.08 MB |

- **All 35 earlier successes held up.** Ten other answers improved. The three misses concerned deputies for spoken translation, inventory counts and handling supplier bills. Each time the reader cited a different subject and returned the wrong person. It never abstained on this test.
- **Storage** included a 2,939,252-byte archive and 143,288-byte index. The reader extracted 756 candidate events from a stream containing 512 planted facts. Its rules also matched background comments.
- **On an M5 MacBook Air**, the [process peaked at 423 MB](../runs/dev/events-test.time). Input generation and packing took 45.96 s, encoder loading 0.26 s and indexing 12.56 s. With the index and encoder loaded, median lookup took 48 ms and p95 took 113 ms. Other workloads were running during measurement.

## How the reader works

1. **Scan comments.** Use the same [ordinary comment scanner](../experiments/semantic.py) as the baseline. It accepts short lines containing a hash token and at least four words. It can pick up strings, skip long comments and miss other forms of prose.
2. **Extract relations.** The [reader](../experiments/event_memory.py) recognizes English cues for managers, deputies, contacts, team assignments, offices and meeting locations. It stores normalized subjects, relation labels, token ranges and one quantized 384-byte BGE vector per distinct key. It records team names as keys for location lookup. It discards extracted answer fields and dates after indexing.
3. **Choose a subject.** Parse a question using the same role vocabulary. Prefer an exact normalized key. Otherwise compare BGE-small embeddings among keys with the required role. Abstain below 0.65 cosine similarity or when the two highest scores differ by less than 0.005. These development thresholds are heuristic. Similarity is not a probability.
4. **Read the evidence.** Decode matching spans from the sealed archive and parse them again. For a contact, sort by English month within a single year, or by archive position if all entries lack dates. Reject duplicate months and mixtures of dated and undated entries. For a city, follow the audit assignment to a named team, then retrieve its office or meeting location.
5. **Grade independently.** The [evaluator](../experiments/eval_events.py) supplies only the question to the reader. The combined score requires the exact name or city after normalization and all required half-open source token ranges. Missing evidence, a wrong answer and an abstention each count as a failure.

## Scope

- **Known task family.** This reuses an existing benchmark whose templates and earlier test results were already available. We used the development split to choose the rules and froze the reader before rerunning the test split. The solver contains a role vocabulary. It receives no subject synonym pairs, answer list, question labels or known token offsets.
- **Limited extraction.** Expect short statements and one-word names in title case. Organizations need explicit labels such as “Team” or “Group”. The parser can accept unrelated comments and miss real assignments. An unrecognized update can leave a stale answer.
- **Separate from KV reconstruction.** This benchmark uses BGE-small and the Qwen tokenizer. No Qwen language model generates the answers. It measures what a specialized reader can recover from the token archive.

## Reproduce

Follow the [environment setup](method.md#reproduce) and install only the [BGE-small checkpoint](history.md#reproduce-locally) from the search benchmark in addition to the Qwen tokenizer. Run from the repository root.

```bash
mkdir -p results
python experiments/eval_events.py --dense "$HOME/models/kv-rebuild/dense" \
  --split test --out results/events-test.json
python -m unittest discover -s experiments -p test_event_memory.py -v
```

Use `--split dev` with a different output path for the [development run](../runs/dev/events-dev.json). The [tests](../experiments/test_event_memory.py) recompute the reported scores and check that the test archive, questions and required evidence match the baseline.

## Would it notice a change in the source?

We froze the reader, then tested it on [two new 4M-token archives](../runs/dev/changed-events.json). The same 32 new subjects appear in both, together with 32 distractors. The [generator](../experiments/changed_events.py) rotates the people assigned to each role and swaps office and workshop cities. Every answerable question now has a different answer at the same source offset. The most recent contact by date appears **before** the preceding update in the file.

| Test | Correct on both archives |
|---|---:|
| Manager or deputy from a description with zero shared words | 28/32 |
| Same responsibilities, different question wording | 28/32 |
| Current or immediately previous contact by month | 32/32 |
| Audit assignment followed by office or workshop city | 32/32 |
| Withhold an answer when a required fact is missing | 32/32 |

- Each success requires both answers and all their supporting spans. For the missing facts it requires two abstentions. Reworded queries reuse the same facts and count as a robustness check.
- Four topics failed. The reader confused music tuition with instrument rentals, abstained on fare collection and misread words inside descriptions as time or location instructions.
- Storage was 3.08 MB per archive including its index. The [paired process](../runs/dev/changed-events.time) peaked at 908 MB while holding two archives. The two warm median latencies were 33 and 38 ms under concurrent load.
- The two archives share a schema, question forms and Python background. This tests sensitivity to changed values and order. It cannot establish general language understanding.

```bash
python experiments/changed_events.py --dense "$HOME/models/kv-rebuild/dense" \
  --out results/changed-events.json
```
