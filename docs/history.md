# Can a small model answer questions about a 4M-token archive?

Two separate steps can fail. First the search must find all the relevant facts. Then Qwen must choose the right answer. We score each step on the same 48 held-out questions.

## Results on an M5 MacBook Air

| Metric | [Marked notes](../runs/dev/marked.json) | [Ordinary comments](../runs/dev/comments.json) |
|---|---:|---:|
| Searchable passages | 512 | 28,299 |
| All evidence found by BM25 in ten passages | 18/48 | 18/48 |
| All evidence found by dense search in ten | 31/48 | 29/48 |
| All evidence found after following links in ten | **46/48** | **41/48** |
| All evidence retained after narrowing the selection | 44/48 | 40/48 |
| Answers from ten dense matches | 17/48 | 16/48 |
| Answers from ten linked matches | 15/48 | 16/48 |
| **Answers from focused selection** | **38/48** | **35/48** |
| Answers given only the original gold passages | 39/48 | 39/48 |
| Median prompt length after selection | 88 tokens | 86 tokens |
| Median / p95 time to focused answer | 188 / 262 ms | 211 / 277 ms |
| Prepare and pack input | 5.51 s | 5.61 s |
| Build and open index, excluding weights | 0.86 s | 24.00 s |
| Archive + serialized index | 3.18 MB | 17.03 MB |
| Peak process footprint, including models | [1.66 GB](../runs/dev/marked.time) | [1.89 GB](../runs/dev/comments.time) |

**More complete retrieval alone barely helped Qwen answer.** Narrowing the evidence and labeling the order of repeated facts made a bigger difference. The focused reader also uses an extra reranker for individual facts, so this comparison measures the combined change. The two trials reuse the same questions and should not be counted as 96 independent tests.

| Ordinary comments | All evidence in linked ten | All evidence after selection | Dense answers | Focused answers |
|---|---:|---:|---:|---:|
| Paraphrases | 10/16 | 9/16 | 8/16 | **9/16** |
| Changing contacts | 16/16 | 16/16 | 8/16 | **12/16** |
| Two-hop locations | 15/16 | 15/16 | 0/16 | **14/16** |

### Where it worked and where it broke

- **Two hops** · At token 594,157, Team Moss audits data privacy. At 3,179,286, Team Moss holds a workshop in Paris. Asked for the workshop city of the team auditing data privacy, Qwen [answered Paris](../runs/dev/comments.json#L833).
- **Retrieval error** · [Who oversees media outreach?](../runs/dev/comments.json#L6104) Mark manages public relations. Search found this in the first ten, then the selection step dropped it. Qwen answered Paul.
- **Reading error** · The tree-planting contact changed from Grace to Carla to Adam. Qwen saw all three entries but [chose Grace](../runs/dev/comments.json#L4706) when asked for the contact immediately before the last change. It answered 8/8 current-contact questions and 4/8 previous-contact questions.
- **Failure split** · In ordinary comments, seven questions lacked at least one required passage in the first ten. Narrowing the selection lost one more. Qwen missed five despite receiving the complete evidence. All 35 correct answers had complete supporting spans in their prompts.

## What changed between runs?

- **Marked notes** have a `# Log:` header. The indexer can find all 512 records by scanning the archive for that header.
- **Ordinary comments** use a plain `#` instead. The scanner indexes comment-like text from the whole Python input. Both versions preserve the same synthetic facts, token offsets, questions and expected answers.
- **Neither version** sends the full stream through Qwen. [The index](../experiments/semantic.py) uses a separate small encoder. [The reader](../experiments/ask_history.py) uses Qwen2.5-1.5B-Instruct 4-bit on reread text. This experiment does not measure a benefit from KV reconstruction.

## What we asked

| Task | Test per question |
|---|---|
| Paraphrase | Find a manager or deputy from a reworded responsibility. The question and required sentence share zero case-insensitive alphabetic words. |
| Temporal | Find all three changes of contact in one year. Answer with the current or immediately previous contact. |
| Multi-hop | Find which team audits a subject, then the team's base or workshop city. Its location can appear earlier than the assignment. |

- [The generator](../experiments/evidence_cases.py) inserts eight facts for each of 64 subjects into 4,194,304 tokens from the Python fixture. Related facts appear in different parts of the archive. The shortest separation between the two required multi-hop facts was 1,491,580 tokens on the test split.
- Development and test use different subjects, with **shared question templates and record structure**. We used development data to choose the ranking weights, number of candidates, grouping rules and prompt. Both test runs use the same code and model hashes.
- Questions provide no gold offsets, category, or answer. The scorer knows all three. Each recorded span is a zero-based half-open range in the source tape. The output lists retrieved evidence, not model-generated citations.
- These are synthetic event logs in a Python background. Strong scores here wouldn't establish general comprehension of the code or arbitrary documents.

## From question to answer

1. **Find candidates.** Store offsets, a 384-byte signed vector for each passage, and a word index. Quantize each BGE embedding by its largest absolute component, then normalize when loading. For ordinary comments, consider a single hash token followed by at least four alphabetic words and a line break within 96 tokens. This can include strings and miss long lines.
2. **Rank ten passages.** Compare BM25, dense cosine similarity, and a hybrid that adds up to 0.12 for lexical matches. Preserve the top three hybrid candidates. Boost neighbors sharing a rare word by up to 0.04 or a rare capitalized name by up to 0.16. Rare means two through eight records. This gives the **linked** set.
3. **Focus the evidence.** Group repeated clauses after removing a possible date prefix and final value. Label their relative order within the retrieved set. Otherwise follow a shared capitalized phrase from the top match, or rerank individual passages with MiniLM and keep one. These heuristics can group unrelated facts and drop correct answers.
4. **Ask Qwen.** Decode passages from the archive, sort by position, and use greedy generation with a ten-token limit. Compare the dense ten, linked ten and focused selection. A separate control gives the exact required passages without order labels. That control tests the reader and is not an upper bound on other prompts.
5. **Score separately.** Retrieval requires every expected span. Answer accuracy requires the entire answer after trimming whitespace, case and one final period. The combined metric requires both. Timing includes query embedding, ranking, archive reads, optional grouping or reranking, and generation with the models loaded. Each run also records setup costs.

## Reproduce locally

Follow the [base setup](method.md#reproduce) for the Python environment and Qwen tokenizer. The experiment uses [BGE-small](https://huggingface.co/BAAI/bge-small-en-v1.5), [MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) and [Qwen2.5-1.5B-Instruct 4-bit](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit). All inference runs locally.

```bash
mkdir -p results
models="$HOME/models/kv-rebuild"
hf download BAAI/bge-small-en-v1.5 --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a \
  --include model.safetensors tokenizer.json --local-dir "$models/dense"
hf download cross-encoder/ms-marco-MiniLM-L6-v2 --revision 233902d25c440f23af6f7d6e94d2946bac0bee0a \
  --include model.safetensors tokenizer.json --local-dir "$models/rank"
hf download mlx-community/Qwen2.5-1.5B-Instruct-4bit --revision 8b403126fc14f14cfc99bb4cfa72ecbc129ea677 \
  --local-dir "$models/instruct"

python experiments/ask_history.py --dense "$models/dense" --rank "$models/rank" \
  --reader "$models/instruct" --split test --out results/marked.json
python experiments/ask_history.py --dense "$models/dense" --rank "$models/rank" \
  --reader "$models/instruct" --split test --plain --out results/comments.json
```

Use `--split dev --tokens 65536 --retrieval-only` for a quick check with just the encoder and Qwen tokenizer. Changing the length may change which questions are selected. Keep length, seed and split identical when comparing methods.
