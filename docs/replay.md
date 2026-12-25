# KV Rebuild · When is KV cache reconstruction faster?

We compared [local KV reconstruction](../experiments/cone.py) with rereading for exact-ID lookups and with full replay for state recovery. Both tests used [Qwen2.5-1.5B in BF16](../experiments/native.py), MLX 0.32.5 and an Apple M5 with 32 GB of unified memory. Times are medians from one paired run per test. Each task used a different 4,194,304-token input. Compare rows within each task only.

| Task | Method | Outcome | Time |
|---|---|---|---:|
| Answer a question containing the exact job ID | Search, then reconstruct the original local KV | 32/32 correct | 1.831 s |
| Same questions | Search, then feed the matching tokens to Qwen again | 32/32 correct | 0.552 s |
| Restore the state of a known block | Run the full stack on 30 blocks | 12/12 agreed with selective replay | 2.438 s |
| Same blocks | Run only the layers needed to reconstruct the target | 12/12 agreed with full replay of those blocks | 1.251 s |

**For these record lookups, use simple rereading.** For inspecting a past computation or restoring a local checkpoint, the selective replay reduced median time by 49%. These observations are specific to the local attention pattern in this implementation. They establish neither a speedup over other inference engines nor equivalence to full attention. The 12 checkpoints are a subset of the earlier 71, so the counts cannot be added.

## Time from question to answer

The timer starts with the archive already built and the model loaded. For each of the [32 paired lookups](../runs/comparisons/lookups.json), [the reader](../experiments/readback.py) measures the full scan for a unique job ID, then prepares the model's KV for the matching 25 tokens. Once that KV is ready, Qwen processes the question and generates six tokens.

| Elapsed time from the start of a lookup | Reread the passage | Rebuild local KV |
|---|---:|---:|
| Median time to find the ID | 344.25 ms | 345.40 ms |
| Median time until KV is ready | 381.50 ms | 1,444.75 ms |
| Median time to finish decoding | 551.60 ms | 1,831.20 ms |
| Slowest complete answer | 593.60 ms | 1,982.10 ms |

Each row is cumulative. To reproduce the middle milestone, add `search_seconds` and `seek_seconds` **for each question**, then take the median. The first and third medians use `search_seconds` and `total_seconds` directly.

## How we tested

**Lookups.** [compare_lookups.py](../experiments/compare_lookups.py) rebuilds the exact compressed archive used in [the original lookup test](../runs/readback.json) and checks the archive checksum, sampled questions and offsets. It alternates the order of the two readers for each pair. Both use the same linear token search, four opening tokens, 25 tokens around the match, prompt and six-token greedy answer. One rebuilds the contextualized state for those 25 positions. The other processes their IDs directly after the four opening IDs. Both run the model. Neither is given the correct answer. Search and generation count toward elapsed time. Model loading and constructing the archive do not.

The scorer checks six-digit codes (14) or the first color field (18), exactly as in the original test. Both pass all fields, although complete generated strings agree on only 19/32 because of extra text. Plain rereading is faster in all 32 pairs. Both readers get the same questions as in the original test. This is a narrow diagnostic, with no held-out generalization claim. [Per-question output](../runs/comparisons/lookups.json)

**State recovery.** [compare_replay.py](../experiments/compare_replay.py) checks the Python archive against the recorded digest and byte counts. It takes 12 evenly spaced entries from the original list of 71 checkpoints, does one unscored warm-up pair, then alternates method order. Both methods read the opening block, 28 predecessor blocks and the target, for 1,920 input positions. The simple control runs every layer on each block. The existing `cone.seek` computes progressively more layers as it approaches the target. Both compute and synchronize all target KV and final hidden tensors, then compare their BF16 bit patterns outside the timer. All 12 pairs match, including the last block. The selective implementation is faster in all 12 pairs. [Per-block output](../runs/comparisons/replay.json)

The earlier [continuous audit](../runs/continuous.json) compared 71 reconstructions against an uninterrupted reference under the same modified attention rules. The new pilot only compares the two reconstruction methods. It does not repeat that 82-minute audit. [Method and memory accounting](method.md)

## Reproduce

Follow the [project setup](method.md#reproduce) and run these commands from the repository root. Each script creates a fresh archive locally. Choose unused output paths.

```sh
python experiments/compare_lookups.py --out results/lookups.json
python experiments/compare_replay.py --out results/replay.json
```

## Can we change an old record and undo the change?

**9/9 correct answers across three edits to the 4M archive.** For each job, Qwen answered once from the original tape, once from the edited version and once more from the original. The three six-token changes started at positions 1,048,929, 2,097,768 and 3,146,370.

| [Fixed-width edits](../runs/research/edit-replay.json) | 32,768 positions | 4,194,304 positions |
|---|---:|---:|
| Median time to create a revised tape | 7.6 ms | 27.4 ms |
| Median time to repack all IDs | 5.5 ms | 1,075.6 ms |
| Tapes identical to complete repacks | 3/3 | 3/3 |
| Before, after and undo lookups | 9/9 | 9/9 |
| Changed local states matching replay controls | 3/3 | 3/3 |
| Greedy choices matching the control | 12/12 | 12/12 |
| BF16 logits matching the control | 1,823,232 | 1,823,232 |

- The [edit function](../experiments/edit_replay.py) verifies the prior IDs at a known offset, recompresses affected pages and copies the other payloads into a new tape. The original stays available for undo. Each edit here touched one page. Copying the rest still costs time proportional to archive size.
- Timings exclude locating the edit, checking the new tape and running Qwen. The nine 4M lookups took a median 1.25 s each. [Peak process footprint](../runs/research/edit-replay.time) was 3.47 GB for the complete test. Another GPU task ran during part of it.
- Each edited block differed from its original state. For the 32K control we recomputed from the beginning through the changed block. At 4M we ran every layer over the local dependency window of the independently repacked tape. These tests cover equal-width edits and local attention. They do not update an entire dense KV history.

```bash
/usr/bin/time -lo results/edit-replay.time python experiments/edit_replay.py \
  --inference --out results/edit-replay.json
```
