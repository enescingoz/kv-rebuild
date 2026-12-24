# Can Qwen recover one rare token from an old passage?

**0/8 greedy hits with stock Qwen and 0/8 after adjusting distant keys.** A direct search of the same archived input recovered all eight. The prompts are verbatim cues and the target is the next token that actually appeared in that history.

A separate [code prediction test](rotary_distance.md) showed a large average accuracy gain with adjusted keys. These eight difficult examples show why that result cannot establish reliable recall.

## What changed when we hid the source?

| Qwen2.5-1.5B after 262,144 real tokens | Stock | Adjusted keys |
|---|---:|---:|
| Correct greedy choice, full history | 0/8 | 0/8 |
| Correct with the source block hidden | 0/8 | 0/8 |
| Correct with the preceding block hidden | 0/8 | 1/8 |
| Target margin higher with source than preceding block | 4/8 | 8/8 |
| Median difference in that margin | +0.016 | +0.391 |
| Target margin higher with full history than with source hidden | 4/8 | 8/8 |

The source influenced the adjusted scores on all eight cues. One adjusted target tied for the highest score, but greedy selection chose another token. That case counts as a miss. All eight examples share the same history.


### How we tested direct use of a passage

1. Freeze eight positions before running the model. Each comes from a different 16,384-token range within the first half of the same real 262,144-token prefix. Each target is a single rare identifier-shaped token. It occurs once in that prefix. Comments and strings can also contain these forms. The sample deliberately selects rare targets.
2. Give Qwen only the exact 32 token IDs immediately preceding each target, as a new prompt starting at position 262,144. The cue and original answer are in the same 512-token historical block. No answer tokens are appended. The original input tape and all stored KV remain unchanged.
3. Run each cue with all keys and values, with the source block removed, and with its immediate predecessor removed. Both shorter inputs omit exactly 512 historical rows in every layer. The predecessor cannot have attended to the later source in a causal decoder. Suffix positions remain absolute. Apply any rotary adjustment before removing rows.
4. For each run compute the correct token’s logit minus the highest competing logit across the vocabulary. Compare this margin when omitting the preceding block versus omitting the source. A positive difference favors keeping the source. Also compare the intact prefix against source removal to check whether removing the predecessor helped.
5. Score an answer only if greedy decoding actually selects the correct token. A tie at the top can yield rank one and a wrong choice. Removing a block cannot erase the information that reached later cached states. The source also contains nearby code, so this test cannot isolate a single token’s contribution.

[Code](../experiments/passage_use.py) · [Conditions and indexing tests](../experiments/test_passage_use.py). The reports store cue fingerprints, match indicators and scores without source text. Each pair is a separate process. Each process checks all 28 original KV layers before and after the branches and reads one 5.64 GB packed prefix after manifest validation.

| Rare token positions | Measurements | Peak process |
|---|---|---:|
| 8,850 and 24,509 | [Pair 0](../runs/research/passage-0.json) | [1.81 GB](../runs/research/passage-0.time) |
| 40,805 and 58,204 | [Pair 1](../runs/research/passage-1.json) | [1.81 GB](../runs/research/passage-1.time) |
| 73,408 and 89,951 | [Pair 2](../runs/research/passage-2.json) | [1.81 GB](../runs/research/passage-2.time) |
| 106,147 and 122,952 | [Pair 3](../runs/research/passage-3.json) | [1.81 GB](../runs/research/passage-3.time) |

Use the same cache as the real-history runs below.

```bash
for pair in 0 1 2 3; do
  /usr/bin/time -lo "results/passage-$pair.time" python experiments/passage_use.py \
    --audit runs/research/audit-262144.json --build runs/research/seg-262144.json \
    --quality runs/research/quality-786432.json --directory results/long --extrapolate \
    --pair "$pair" --out "results/passage-$pair.json"
done
```

## If we already have an exact quote

[Quote scan](../experiments/quote_scan.py) searches one authorized token range. It returns the longest continuation shared by **every** occurrence of a cue, up to the requested limit. It stops at a disagreement or the first occurrence that reaches the end of the range. Missing cues return zero occurrences. The caller gets the first matching offset so it can open the source.

- **Same 262K test** · All eight cues were unique by construction. Direct search recovered all 32 following tokens each time, including the rare token. This is a check that the information remains available. The selected examples make the task easy for exact search.
- **Wider 4M sample** · Randomly choose one position in each of 1,024 successive 4,096-token regions. Require enough room for 32 tokens on either side. At that same position try four cue lengths. Score only historical continuations already present in the archive.
- **Cost** · One batched scan for the 4,096 requests took **2.05 seconds**, excluding input verification and sampling. The [whole test process](../runs/research/quote-trial.time) peaked at 0.13 GB, including the reference token array. The lookup keeps a temporary trie of queries and a page overlap. It loads no model weights.
- **Scope** · Results count sampled positions. Some cues repeat. Exact copying requires matching token IDs and a caller-supplied history boundary. It does not answer paraphrased questions or predict new text.

| Tokens supplied | Unique match | At least one ID recovered | At least eight | Full 32 | Total matching IDs returned |
|---:|---:|---:|---:|---:|---:|
| 4 | 175 | 591 | 331 | 267 | 10,121 |
| 8 | 310 | 883 | 619 | 501 | 18,587 |
| 16 | 417 | 976 | 806 | 680 | 24,315 |
| 32 | 500 | **1,010** | 919 | **804** | **27,957** |

Every row has 1,024 positions. All returned IDs matched the source. With 32-token cues, 14 positions had no agreed next token and 220 lacked a full agreed 32-token continuation. Shorter returns count only for the tokens actually recovered.

[Benchmark](../experiments/quote_trial.py) · [Counts](../runs/research/quote-trial.json) · [Boundary and ambiguity tests](../experiments/test_quote_scan.py)

### Reproduce the scan

Use the complete original Python tape from the [segmented build](segmented_dense.md#reproduce). The lookup itself needs only the tape. The benchmark separately checks the token and tape digests against the recorded control.

```bash
/usr/bin/time -lo results/quote-trial.time python experiments/quote_trial.py \
  --tape results/long/history.qbc --control runs/research/boundary-reference.json \
  --out results/quote-trial.json
```

For a custom batch, pass a JSON array containing one array of integer token IDs per cue. Specify the start and exclusive stop of one history the caller may read. Search each separate history independently. A range spanning two histories can return a continuation across their boundary.

```bash
python experiments/quote_scan.py --tape results/long/history.qbc \
  --cues results/my-cues.json --start 0 --stop 262144 --limit 32
```
