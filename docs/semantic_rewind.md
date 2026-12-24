# Resume Qwen at the passage found by a question

**61 of 64 paraphrased questions led to the exact historical model state.** The other three were search failures. Once given the correct positions, replay reproduced all 64 states. Answer generation still made errors.

## What the numbers mean

Search located **61/64** assignments in the 4,194,304-token stream. Two results pointed to the wrong sentence and one was ambiguous. The comparison below uses the 61 correct hits and the [continuous local stream](../runs/overnight/semantic-reference.json) as the reference.

| [Same 61 locations](../runs/overnight/semantic-stream.json) | Reread opening tokens and sentence | Restore local KV |
|---|---:|---:|
| Starting KV matched | 0/61 | 🟢 61/61 |
| Greedy IDs matched at the same generation step | 109/976 | 🟢 976/976 |
| All 16 score vectors matched | 0/61 | 🟢 61/61 |

- **Replay with the location supplied** recovered **64/64** states, 1,024 token IDs and 155,582,464 logits. Correct search hits accounted for 148,289,536 of those logits.
- **Speed.** From search through 16 predictions, the median was **0.95 s** for rereading and **1.59 s** for rewind. This includes the two wrong hits and excludes the ambiguous result.
- **Answers.** Across all 64 questions, the [event reader](role_search.md) returned the correct name 61 times. Qwen got 60 names right using full restored KV and 54 using compacted KV. See the [six controls](#does-it-help-answer-questions).

- **Scope.** Synthetic English assignment notes in Python, with paired subjects such as runway resurfacing and runway illumination. Each question and its target sentence share no English words. We reused the [replication set](../experiments/alias_replication.py). Questions use two templates. This is a test of integration, with no new holdout claim.
- **Search.** BGE and Qwen3 rank subjects. The event reader parses names to validate the selected statements. Only the token range passes to the generator. Neither the parsed name nor the expected answer is supplied as a hint.
- **Replay.** A [sequential reference](../runs/overnight/semantic-reference.json) processed every block independently of search. At each target it saved fingerprints of the visible KV, last hidden vector and next 16 vocabulary vectors, plus the greedy token IDs. The process [peaked at 3.45 GB](../runs/overnight/semantic-reference.time) and the measured pass took 51 minutes. This pass is for verification only.
- **Arbitrary boundaries.** 63 of the 64 target sentences ended inside a 64-token block. [Rewind](../experiments/rewind.py) reads at most 1,920 input positions up through the end of the match. It pads later rows with zeros to preserve the original matrix shape, uses causal masking, discards the placeholders and branches before eviction. It never needs later input to regenerate the earlier state. Seeking within a compressed page can decompress that whole page.
- **Scoring.** The [runner](../experiments/rewind_trial.py) finishes all predictions before opening the reference file. Matching means equality of all recorded SHA-256 fingerprints over BF16 bytes and all generated token IDs. Only after grading does it separately retry the three missed positions by true offset.
- **QA.** A separate decoder call uses either the whole restored cache or a compact version with the first four positions and just the matched sentence’s KV. It appends the question and scores the first alphabetic word of six generated tokens as a name. This selection changes the model's context. An exact historical state does not guarantee a correct answer.

## Memory and latency

| Same 64 questions | [Resident search model](../runs/overnight/semantic-trial.json) | [Streamed search model](../runs/overnight/semantic-stream.json) |
|---|---:|---:|
| Peak process footprint | [5.42 GB](../runs/overnight/semantic-trial.time) | [4.31 GB](../runs/overnight/semantic-stream.time) |
| Median search | 236 ms | 365 ms |
| Median through local state ready | 956 ms | 1,013 ms |
| Median through 16 predictions and verification hashes | 1.54 s | 1.59 s |
| Median search + rebuild + compact QA | 1.17 s | 1.22 s |

The [streamed ranker](../experiments/stream_ranker.py) keeps the embeddings and eight of 28 layers in memory. It reads the remaining frozen BF16 layers as needed. Both runs chose identical spans and produced identical signatures and raw replies. Search times include all questions. Timings after search cover the 63 unique results, including wrong ones. Models, tape and index were ready. QA time excludes the separate continuation verification. Shared-machine timing varies.

The archive took 2,939,943 bytes, the event index 142,802 bytes and the maximum 92-position local KV 2,637,824 bytes. Their sum is **5.72 MB**. This sum counts stored bytes and logical KV only. Use the measured process footprint for the running system. Attention remains local.

## Does it help answer questions?

**121/128 from full restored KV and 120/128 from rereading the same visible tokens.** Both paths got the same 120 right and both missed seven. One additional question was correct only with the restored KV. Rereading was faster. These two previously used synthetic fixtures give no compelling evidence of a QA advantage. For a precise branch, the test is stricter. The bare reread matched **zero** of the 61 reference logit sequences on the replication set.

| Same question and decoder, different context | Replication | Original challenge | Median time on replication |
|---|---:|---:|---:|
| No evidence | 0/64 | 0/64 | 0.59 s |
| First four tokens and bare note, reread | 40/64 | 38/64 | 0.66 s |
| Same, with the comment prefix | 53/64 | 56/64 | 0.65 s |
| All visible IDs reread in one pass | 60/64 | 60/64 | 0.64 s |
| Compacted historical KV | 54/64 | 58/64 | 1.31 s |
| Complete historical local KV | 60/64 | 61/64 | 1.21 s |

[Paired controls](../runs/overnight/semantic-controls.json) rotate method order. Every method uses the same search result. An ambiguous search counts as a miss. The no-evidence method receives the question only. The visible IDs include the four opening anchors, the 24-token previous tail and the current block up to the match. One-pass rereading lacks historical dependencies in the deeper layers. The full-state QA branch appends the same question directly to the restored KV with a separate 256-position capacity. The [process peak](../runs/overnight/semantic-controls.time) was 4.35 GB.

## Try a branch

Use the [model setup](method.md#reproduce) and, for semantic search, [the two search checkpoints](role_search.md#reproduce). Use your own trusted files. Token archives and indexes are recoverable, private input.

```bash
mkdir -p results
models="$HOME/models/kv-rebuild"
printf '%s\n' '# The manager for runway illumination is Kate.' \
  '# The manager for runway resurfacing is David.' \
  '# End of archived assignments.' > results/example.py
python experiments/reopen.py pack results/example.py results/example.qbc \
  --events results/example.ev --dense "$models/dense"
python experiments/reopen.py resume results/example.qbc \
  --events results/example.ev --dense "$models/dense" --reranker "$models/reranker" \
  --question "Who oversees installing lights where airplanes take off and land?" --steps 5
```

Add `--answer` to also generate a name from the restored state. The question locates an assignment. The CLI generates a **new continuation** after that line, which can differ from the next line in the original file. For an arbitrary UTF-8 file, omit the index options when packing. Resume with a token count or a unique exact token sequence. Leading spaces matter. A separate suffix starts a new branch without overwriting the archive.

```bash
python experiments/reopen.py resume results/example.qbc --quote ' Kate' --steps 5
python experiments/reopen.py resume results/example.qbc --end 5 --suffix ' New task' --steps 5
```

## Reproduce the 4M experiment

```bash
python experiments/rewind_reference.py --out results/semantic-reference.json
/usr/bin/time -l python experiments/rewind_trial.py --dense "$models/dense" \
  --reranker "$models/reranker" --reference results/semantic-reference.json \
  --stream-ranker --out results/semantic-stream.json
python experiments/rewind_controls.py --dense "$models/dense" \
  --reranker "$models/reranker" --out results/semantic-controls.json
PYTHONPATH=experiments CHECK_MODEL=1 python -m unittest test_rewind_results -v
```

Omit `--stream-ranker` and choose a different output filename for the fully resident comparison.
