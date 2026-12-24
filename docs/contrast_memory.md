# Does it help to know who said it?

**Yes for retrieval on LongMemEval-S.** On 288 questions held out from tuning, the CPU ranker found every required session in the top five for **248** questions within their original histories. Whole-session BM25 found them for **232**. In a harder test mixing many histories, coverage rose from **134 to 167**. We measured session retrieval only. A retrieved passage can still be stale, ambiguous or misunderstood.

| Held out, 288 questions | Own top 5 | Own top 10 | Mixed 4M top 5 | Mixed 4M top 10 |
|---|---:|---:|---:|---:|
| Whole-session BM25 | 232 | 257 | 134 | 166 |
| Cleaned words and suffixes | 245 | 260 | 128 | 163 |
| Add best matching turn | 247 | 267 | 146 | 188 |
| **Also weight user turns** | **248** | **267** | **167** | **206** |
| [BM25 + BGE](conversation_search.md) | 263 | 281 | 150 | 190 |
| [With Qwen reranking](public_qa.md#search) | 262 | 284 | 173 | 209 |

- **What helped most?** In the mixed archives, weighting user turns added 21 top-five successes on balance. Within the right history it added just one. Against plain BM25 the final ranker gained 39 and lost 6 mixed, gained 21 and lost 5 within history.
- **What still fails?** The reranker led on all four held-out measures. Across the full dataset, the new CPU ranker found every required session for only 9 of 30 preference questions in mixed search. Within their own histories it got 23 of 30, down from 26 with BM25.

| [All 470 questions](../runs/research/contrast-cpu.json), including tuning | Own top 5 | Own top 10 | Mixed 4M top 5 | Mixed 4M top 10 |
|---|---:|---:|---:|---:|
| Whole-session BM25 | 390 | 424 | 239 | 291 |
| **CPU with turn and speaker scores** | **415** | **439** | **295** | **350** |
| BM25 + BGE | 432 | 455 | 266 | 322 |
| With Qwen reranking | 435 | 461 | 304 | 345 |

## Should the CPU ranker fill the last five slots?

We kept the top five sessions from the [saved neural search](../runs/overnight/public-qa.json) and filled five more slots from the speaker ranking, skipping duplicates. Each search stayed within the original history.

| [Complete evidence within ten sessions](../runs/research/coverage.json) | Neural | Speaker | Combined | Combined gains / losses vs neural |
|---|---:|---:|---:|---:|
| All answerable questions | **461/470** | 439/470 | 451/470 | +1 / −11 |
| Same eight pools held out for the CPU ranker | **284/288** | 267/288 | 277/288 | +1 / −8 |

Keep the neural ranking when accuracy within a history matters most. The CPU index is an option when the search model would take too much memory. This follow-up used the same questions after reviewing the ranking results. The [timing log](../runs/research/coverage.time) includes rebuilding the lexical indexes.

## Method and limits

- The [CPU index](../experiments/contrast_memory.py) takes sessions of `(is_user, text)` turns. No question, label, account ID or answer is indexed. It drops common English words, strips some suffixes and stores compressed 32-bit word hashes and counts per turn. Hash collisions and imperfect stemming can affect results.
- Sum BM25 scores for the whole session and its strongest turn. Add `weight × (user-only session + 2 × strongest user turn)`. The weight is 0.1 for “you” or “your”, since the question may refer to an assistant reply, and 1 otherwise. IDF counts matching sessions within the search scope. Each turn gets its own length normalization. Ties keep input order.
- The [evaluator](../experiments/contrast_memory_eval.py) reconstructs the 13 candidate pools of 4,194,304 tokens from the [earlier run](../runs/dev/longmemeval.json). The clipped final filler session gets no user bonus. All 940 BM25 ranks of the last required session matched. Model-based comparisons reuse published ranks. Scoring checks session IDs only within the original history. The 30 missing-answer questions are excluded from grading, but their histories remain searchable.
- We explored weights on 182 questions in pools 1, 4, 7, 10 and 12 (zero-based), initially leaving the last filler session whole. We froze the ranker before applying it to the remaining eight pools. This split holds out questions for this ranker only. Baseline results were already available and distractor text may repeat between pools.

**Keep users separate.** Mixed search deliberately removes the boundary between simulated users. It can find somebody else's answer. For deployment, separate indexes by authorized history or have trusted application code restrict `index.rank(question, lo, hi)["speaker"]` to an authorized session range before ranking. Returned positions are global. Verify access and the index-to-archive mapping before reading passages. The index checksum checks corruption only. Treat the index as sensitive.

## Cost and reproduction

- Median warm CPU ranking for all three lexical variants took **0.381 ms** within history and **1.906 ms** across a mixed archive. This excludes loading, passage reads and answer generation.
- Median index build and open took **2.38 s** after text preparation. Median serialized index size was **4.21 MB**, or **9.16 MB** when added to the saved token archive size. This index returns session numbers. Token offsets would need separate storage for random access.
- The [single-thread evaluation](../runs/research/contrast-cpu.time) peaked at **481 MB resident memory**. It used a local Qwen tokenizer for pool boundaries. No model weights or GPU are required.

Use the [pinned dataset](conversation_search.md#reproduce), NumPy and tokenizers from the base environment. The default tokenizer is `~/models/Qwen2.5-1.5B/tokenizer.json`. Use a new output filename each time.

```bash
mkdir -p results
python experiments/contrast_memory_eval.py --data data/longmemeval_s.json --out results/contrast.json
python experiments/coverage_union.py --data data/longmemeval_s.json --out results/coverage.json
PYTHONPATH=experiments python -m unittest test_contrast_memory
```

## Search archived messages without model weights

The [lexical archive experiment](../experiments/lexical_archive.py) uses Qwen’s tokenizer to encode and decode archived text. It needs no embedding model, neural reranker or language model for retrieval.

1. Verify the 13 original 4M archives by digest. Read only the pool sizes and tape metadata from the layout report.
2. Build a separate compressed word index for each authorized history from the speaker and text of each turn. Score every conversation in that history. Mixed histories are excluded from this test.
3. Retrieve excerpts of the five highest-ranked sessions. Validate speaker, date, message and token ranges against the tape. Compare word overlap with the speaker-aware rule at five and ten excerpts.
4. Save ten word-overlap matches per question, or all available excerpts if fewer, in source order for a separate reader. Score annotated turns only after selecting the excerpts for the pool.

### What did the word index recover?

| [LongMemEval-S within each history](../runs/research/lexical-archive.json) | 5 results | 10 results |
|---|---:|---:|
| All required conversations | 415/470 | 439/470 |
| A marked turn per required conversation, word overlap | 322/470 | **367/470** |
| Same test, speaker-aware message ranking | 318/470 | 364/470 |

- All 13 reconstructed 4,194,304-token archives matched their original digests. The search was restricted to the question's own history. This run used all dated messages, including messages later than the question. The [time-limited experiment](time_memory.md) evaluates a stricter setting.
- Among the passages selected from five conversations, **393/470** had evidence from every required conversation before the final excerpt limit. The ten-excerpt overlap rule lost 26 of those. Thirty missing facts are excluded from these scores.
- Median search took **687 ms** with the tape and index ready. The [CPU process](../runs/research/lexical-archive.time) took 744 seconds end to end and peaked at **0.29 GB**. Median archive size was 4.94 MB. The separate indexes for the evaluated histories in each archive took a median 4.84 MB.

The benchmark harness keeps the underlying structured messages for boundary checks. Index sizes cover the word postings for the evaluated histories. They exclude the archive, source metadata and private prompts. The score measures evidence retrieval. Answer generation needs a reader.

Use the [pinned dataset and tokenizer](conversation_search.md#reproduce). Keep the pack and progress file private. Repeat the same command after an interruption to resume from the last verified archive.

```bash
mkdir -p results
RAYON_NUM_THREADS=1 /usr/bin/time -lo results/lexical-archive.time \
  python experiments/lexical_archive.py --data data/longmemeval_s.json \
  --pack results/lexical-archive.pack.json --progress results/lexical-archive.progress \
  --out results/lexical-archive.json
```
