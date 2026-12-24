# Can the reader follow updates across four million tokens?

**43 of 64 current answers had both correct quotes. Rewording the question dropped that to 23.** This [synthetic experiment](../runs/research/timeline-4m.json) moves [64 earlier stories](bridge_memory.md) into one searchable timeline. Every question competes with all the other stories. The reader receives only the question, a timestamp and access to the archive.

| When asked | Both sources in search results | Answered | Exact with both quotes | Correct refusals |
|---|---:|---:|---:|---:|
| Original assignment | 64/64 | 50 | 43/64 | — |
| Assignment changed, only assistant knows the new detail | — | 0 | — | 64/64 |
| User provided the new detail | 64/64 | 51 | 43/64 | — |
| Same date, paraphrase | 44/64 | 37 | 23/64 | — |
| After withdrawal | — | 0 | — | 64/64 |

- **16/64** families passed all five checks. The scoring code checks the connecting name, both source identities and the final phrase. All **276** quoted strings reopened from the original tokens. A real quote can still answer the wrong question.
- **Setup** · The [generator](../experiments/chain_trial.py) shuffles 448 story messages with 69,794 repetitive checklist messages and 115 padding tokens. The histories, roles, dates and all variants are synthetic. These are development cases. The original archive order is independent of the timestamps.
- **Search** · The [reader](../experiments/chain_search.py) searches up to 24 user messages by word relevance and chooses a current name. It searches for that name, reads the linked messages with [MiniLM](extractive_memory.md), then reopens the token ranges. Only user messages up to the query time enter the word scores. The externally supplied dates and roles are trusted.
- **Size** · The [archive](../experiments/turn_archive.py) verified **4,194,304/4,194,304** original Qwen token IDs. The timeline file took **5,401,911 bytes**, including 698,681 for message tokens, 418,439 for dates, roles and boundaries, 4,284,711 for search and 80 for the header and checksum. The token count covers separately encoded message bodies. The repeated template compresses unusually well.
- **Resource use** · The [CPU process](../runs/research/timeline-4m.time) peaked at **0.53 GB**. Creating, checking and reopening the timeline took 63.28 s. Median query time was **216 ms**, 95th percentile **411 ms** across all 320 questions including refusals, with the reader loaded. This is an extractive memory test. Qwen supplies the tokenizer only. Its dense attention experiment is [separate](extended_cache.md).

## Reproduce

Use the [MiniLM setup](extractive_memory.md#reproduce) and [original Qwen tokenizer](method.md#reproduce). The extra file created with `--save` is optional.

```bash
mkdir -p results
PYTHONPATH=experiments python -m unittest test_turn_archive
/usr/bin/time -lo results/timeline-4m.time python experiments/chain_trial.py \
  --reader "$SPAN_MODEL" --save results/timeline.tln --out results/timeline-4m.json
```
