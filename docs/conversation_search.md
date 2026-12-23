# Can search recover the right conversations?

We tested [LongMemEval-S](https://github.com/xiaowu0162/LongMemEval) in two search settings. Both measure whether the top results include **every session** the benchmark lists as necessary. A question requiring three sessions fails if search finds only two. We do not generate answers or grade reasoning.

- **Original history** limits the candidate sessions to the history supplied for that question. The history boundary is known, the answer sessions are hidden.
- **Mixed 4M archive** removes that boundary. It contains many histories from different simulated users. The query supplies no account or session identifier. This deliberately ambiguous stress test is a KV Rebuild extension, separate from the original benchmark.

## Results

**432/470 within the original histories, 266/470 across mixed histories** with five sessions retrieved. The same questions and archive bytes are used in both settings. Mixing accounts changes both the candidate count and how ambiguous the questions are. The gap cannot be attributed to length alone.

| All required sessions recovered | Within history, top 5 | Within history, top 10 | Mixed 4M, top 5 | Mixed 4M, top 10 |
|---|---:|---:|---:|---:|
| BM25 | 390 | 424 | 239 | 291 |
| Dense | 430 | 453 | 218 | 293 |
| Combined | **432** | **455** | **266** | **322** |

| Combined, top 5 | Within history | Mixed 4M |
|---|---:|---:|
| Updated information | 72/72 | 53/72 |
| Multiple sessions | 106/121 | 42/121 |
| Temporal reasoning | 106/127 | 56/127 |
| Single user session | 64/64 | 50/64 |
| Single assistant session | 56/56 | 55/56 |
| User preference | 28/30 | 10/30 |

- [13 archives](../runs/dev/longmemeval.json) held 1,842 to 1,947 sessions each. Median storage including the index was **11.19 MB** per archive, maximum **11.35 MB**. The [process peaked at 2.11 GB](../runs/dev/longmemeval.time), including the dataset loader and the encoder.
- With the archive and index in memory, ranking took a median **21 ms**. From the question through decoding five mixed-history results took **148 ms**. Those sessions comprised a median **14,716 tokens**, before any model generation.
- Timings were measured on a shared GPU. The ranker computes all three methods together. The measured read time includes ranking. Only the combined method was timed through decoding.

## Method

1. Read the [pinned cleaned release](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f) in file order. Use only timestamps, speaker roles and turn content to build the archive. No question, answer, session ID or evidence label enters the index.
2. Pack as many complete histories as fit in each 4,194,304-token archive. Fill the remainder with the next history, wrapping around on the last archive. The final clipped session, if any, participates only in lexical search. A partly included history is scored in a separate pool that holds its complete text. Compare all recovered token IDs with the uncompressed input.
3. Use BM25 over all session text, BGE-small over the first 128 encoder tokens of each user turn, or their combination. Dense similarity takes the highest cosine across a session's user turns. The combined score adds 0.2 times the session's BM25 score divided by the larger of 10 and the maximum BM25 score in the search pool. Both lexical IDF and normalization are recomputed within each pool.
4. Store signed 8-bit vectors, turn owners, lexical counts and token spans in a compressed [index](../experiments/conversation_index.py) bound to its archive. Lexical words use 32-bit CRCs, so collisions can affect ranking. The [runner](../experiments/longmemeval.py) opens the index and decodes the top five mixed-history hybrid sessions from the tape for every scored query.
5. Score the 470 questions with answers. Exclude the 30 abstention questions because retrieving an answer-bearing session is not their goal. Their histories still participate in the search. For repeated session IDs within a history, any occurrence is sufficient. An ID belonging to another history gets no credit, even when two histories repeat text.

The report records only row numbers, categories, ranks, sizes, timings and digests. Rank means the position of the **last required session**. Ties use input order. This is a retrieval comparison between three fixed methods. The language models used for other experiments and the KV replay code are not involved.

## Reproduce

Use the [base environment](method.md#reproduce), the Qwen tokenizer and [BGE-small](history.md#reproduce-locally). Keep the downloaded dataset local.

```bash
mkdir -p data results
curl -fL 'https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json' \
  -o data/longmemeval_s.json
python experiments/longmemeval.py --data data/longmemeval_s.json \
  --dense "$HOME/models/kv-rebuild/dense" --out results/longmemeval.json
```

Use `--limit 1` to check one archive. The runner verifies the dataset digest and records whether the report covers all histories. Use a fresh output path for each run.
