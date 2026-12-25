# Find a record or restore a local KV state

**For an exact job ID, rereading won all 32 pairs.** To recover the model’s past computation, selective replay matched the slower full replay on all 12 sampled blocks.

| Task | Median | What Qwen gets |
|---|---:|---|
| Answer by rereading | **552 ms** | The opening tokens and a 25-token passage |
| Answer by restoring local KV | 1.83 s | The passage’s original local state |
| Rebuild a known block | **1.25 s** | The same state as running all layers on the 30 required blocks |

These tests used different 4M-token inputs on the same M5 MacBook Air with Qwen2.5-1.5B BF16 and MLX 0.32.5. Lookups start with an existing archive and the model loaded. They skip the separate [82-minute stream and replay audit](method.md#full-run-on-python-source).

## Time from question to answer

[The test](../experiments/compare_lookups.py) sampled 32 of 4,096 synthetic jobs using the finished archive’s checksum as the seed. Both readers searched for the exact ID, prepared 25 tokens around it and generated six tokens. We alternated which reader went first.

| Elapsed time from the start of a lookup | Reread the passage | Rebuild local KV |
|---|---:|---:|
| Median time to find the ID | 344.25 ms | 345.40 ms |
| Median time until KV is ready | 381.50 ms | 1,444.75 ms |
| Median time to finish decoding | 551.60 ms | 1,831.20 ms |
| Slowest complete answer | 593.60 ms | 1,982.10 ms |

Each row measures elapsed time from the question. For the middle step, add `search_seconds` and `seek_seconds` per question before taking the median.

- **32/32 fields correct** with either method. We checked 14 access codes and 18 colors.
- **19/32 complete replies identical**. Extra generated text accounts for the difference.
- These questions include the exact ID. [Paraphrases](semantic_rewind.md) use a different search method.

[Original questions](../runs/readback.json) · [Paired answers and timings](../runs/comparisons/lookups.json)

## Restoring a known block

[Selective replay](../experiments/cone.py) computes only the layers that can affect the target block. The control runs every layer on the same opening block, 28 predecessors and target block, up to 1,920 positions in total.

| [12 paired checks](../runs/comparisons/replay.json) | All layers | Selective replay |
|---|---:|---:|
| Median time | 2.438 s | **1.251 s** |
| Bitwise KV and hidden state | Reference | **12/12 matched** |

Selective replay was **1.95× faster** by median time. These 12 blocks are a subset of the [71 original checkpoints](../runs/continuous.json). We excluded one warm-up pair, alternated order and compared the synchronized BF16 results outside the timer.

## Reproduce

Follow the [MLX setup](method.md#reproduce). Each command builds its own archive. Choose new output paths.

```bash
python experiments/compare_lookups.py --out results/lookups.json
python experiments/compare_replay.py --out results/replay.json
```

<details>
<summary>Change a record and undo the edit</summary>

For three jobs, we asked Qwen before the change, after it and again using the original archive. The [editor](../experiments/edit_replay.py) checks the old IDs, rewrites affected pages and copies the rest to a new archive. These edits all kept the same token count.

| [Fixed-width edits](../runs/research/edit-replay.json) | 32,768 positions | 4,194,304 positions |
|---|---:|---:|
| Median time to create a revised tape | 7.6 ms | 27.4 ms |
| Median time to repack all IDs | 5.5 ms | 1,075.6 ms |
| Tapes identical to complete repacks | 3/3 | 3/3 |
| Before, after and undo lookups | 9/9 | 9/9 |
| Changed local states matching replay controls | 3/3 | 3/3 |
| Greedy choices matching the control | 12/12 | 12/12 |
| BF16 logits matching the control | 1,823,232 | 1,823,232 |

At 32K we reran from the beginning through the edit. At 4M we ran all layers over the edited block’s local dependencies using an independently repacked tape. Edit timings exclude search, verification and inference. The [complete test](../runs/research/edit-replay.time) peaked at 3.47 GB while another GPU job ran for part of the test.

```bash
/usr/bin/time -lo results/edit-replay.time python experiments/edit_replay.py \
  --inference --out results/edit-replay.json
```

</details>
