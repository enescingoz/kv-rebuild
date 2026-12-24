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

## What changes when we search for the relationship?

**17 of 32 new stories passed all five checks, up from 9.** The new method made four stale guesses, up from two. These results use a second, larger set of stories. Both methods saw the same 4M tokens.

| [32 fresh stories](../runs/research/relations-4m.json) | Word search | Masked relationship search |
|---|---:|---:|
| Previous answer with both quotes | 15/32 | **21/32** |
| Current answer with both quotes | 16/32 | **22/32** |
| Paraphrase with both quotes | 13/32 | **19/32** |
| Correct refusal before the detail arrived from the user | **31/32** | 30/32 |
| Correct refusal after withdrawal | **31/32** | 30/32 |
| Passed all five | 9/32 | **17/32** |

- **Method** · The [index](../experiments/relation_index.py) identifies candidate names in first-person messages. To compare jobs across name changes, it replaces a name with “someone” before embedding the message with BGE-small. Names and response quotes come from the original token ranges. No model was retrained.
- **Dates** · Search excludes future messages and assistant statements before comparing vectors. Among relationships similar to the best match, it uses the most recent. Tied conflicting names trigger a refusal. The second step uses the same word search and MiniLM reader in both methods.
- **Development** · We chose a similarity threshold of 0.86 after checking 16 thresholds on 64 earlier stories. At that setting 181 of 192 subject choices were correct on the earlier timeline. On the expanded archive, 43 of those 64 families passed every check with the new method, compared with 13 using words.
- **Holdout** · We froze the method before inspecting the [32 new stories](../experiments/fixtures/bridges3.json). The [trial](../experiments/relation_trial.py) froze decisions before scoring. Two missed lowercase names caused the four stale answers. Shortened phrases and missing articles also cost exact matches. The synthetic writing patterns and repeated distractors limit what this says about real histories.
- **Storage** · The archive contained 70,428 messages, including 69,755 checklist distractors and one 81-token padding message. All 4,194,304 message token IDs matched. The archive with its word index took 5,413,981 bytes. The additional 198 name vectors and source references took 154,540 bytes. **5,568,521 bytes total**, excluding all models and runtime memory.
- **CPU** · [Peak process footprint](../runs/research/relations-4m.time) was 0.48 GB. Building and reopening took 50.57 s plus 23.02 s for the relationship index. Across 480 questions and refusals per method, median times were 110 ms for word search and 70 ms for the relationship index. The methods alternated order and shared the page cache. All 394 and 558 cited spans respectively reopened successfully.

Use the [pinned BGE-small files](history.md#reproduce-locally) and MiniLM setup above.

```bash
/usr/bin/time -lo results/relations-4m.time python experiments/relation_trial.py \
  --encoder "$HOME/models/kv-rebuild/dense" --reader "$SPAN_MODEL" \
  --out results/relations-4m.json
```

## Do lowercase handles explain the stale guesses?

**Six of eight stale guesses disappeared on a repeat run.** We added an optional rule for single-word lowercase names in phrases like “I play chess with sage”. A relationship with a very different description still returned an old value twice.

| [Same 96 stories, after inspecting failures](../runs/research/relations-lower.json) | Earlier search | With lowercase handles |
|---|---:|---:|
| Previous answer with both quotes | 79/96 | 79/96 |
| Current answer with both quotes | 76/96 | 79/96 |
| Paraphrase with both quotes | 67/96 | 70/96 |
| Correct refusals | 184/192 | 190/192 |
| Passed all five checks | 60/96 | 61/96 |

- The timeline digest and every response from the word-only control were unchanged. This is a development result. The 32 stories above have now influenced the implementation.
- The additional index grew from 198 to 213 names. Combined storage was 5,580,221 bytes. The [CPU run](../runs/research/relations-lower.time) peaked at 0.55 GB.
- Reuse the previous command with `--lowercase` and a fresh output path. The original reader remains the default. Ordinary lowercase nouns can be mistaken for names.
