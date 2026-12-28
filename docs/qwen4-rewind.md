# Rewind a Qwen4 reply after closing the process

Pick a token inside a recorded reply. Recover the model state there, continue
the original answer, or supply a different next input. The original history
and the rest of the recorded answer stay available for another branch.

**Scope** · Three replies after a shared 524,288-token railway log. Each has
one checkpoint just after the final question. Only positions in the recorded
reply are available. You still need the **12.48 GB prefix** and model files.
This measures state recovery. Generating a new answer still runs Qwen.

## What matched?

- **557/557 positions** across the three longest replies, including their
  starting points. After each process restart we checked 102 tensors per
  position against uninterrupted decoding. These cover 30 recurrent matrices,
  30 convolution windows, two extra history tensors and 40 sparse suffix tensors.
- **554/554 distinct next predictions** with matching token IDs, hidden rows
  and full logit digests against the [full-cache references](../runs/qwen4/524288/chat).
  The last position in each reply has no recorded successor. Extra continuations
  of up to eight steps brought the total to 617 comparisons, with overlap.
- **3/3 changed inputs** produced different logits from the original response.
  All 24 new predictions and all three final states matched separate stepwise
  replays from the same post-question checkpoints.
- **Two failures caught**. Using ordinary batched projections changed all
  60 matrix and convolution tensors at each endpoint. Replaying known tokens
  in groups of 32 through Qwen changed 101 of the 102 tensors in every case.

## Try a fork

Use the [tested Apple Silicon environment](qwen4.md#repeat-on-apple-silicon).
A short fresh chat needs no prepared context. Files in `W` contain recoverable
text and model state. Keep them private.

```bash
export PYTHONPATH=experiments
M="$HOME/models/Qwen4-35B-A3B-oQ4e-mtp"
W=$(mktemp -d)
rewind_reply() { python -m qwen4_lowram.rewind_chat --model "$M" "$@"; }

rewind_reply --prompt "Tell me a story in 100 words about a late train in a thunderstorm." \
  --limit 64 --output "$W/story"
rewind_reply --from "$W/story" --after 23 --limit 20
rewind_reply --from "$W/story" --after 23 --replace " However, suddenly" --limit 20
rewind_reply --from "$W/story" --after 23 --export-live --output "$W/branch"
python -m qwen4_lowram.live --model "$M" --root "$W/branch"
```

- `--after 23` restores the state after 23 generated IDs. The next ID has
  been predicted but has no KV yet. Continue to display and consume it once,
  replace it, or use `--prompt` to ask a follow-up that includes it.
- Pass a new `--output` directory to save a child reply. The parent stays
  unchanged. An exported live session keeps only the chosen position and
  can grow in the [ordinary terminal](qwen4-live.md). Fresh recordings stay
  below the 4,096-position disk transition. Each framed prompt can use
  at most 2,048 tokens.
- To work after a prepared prefix, add `--root "$R" --at 524288` to each
  rewind command. Use `--extract` in place of `--export-live`. The extracted
  point opens with `--from "$W/branch" --after 0` and the same prefix.
  It contains no later reply tokens. The shared prefix stays in place.
- Only ordinary greedy decode is recorded. The rewind tool uses its own
  file format. It cannot retroactively recover an unrecorded reply.

## Export without loading the whole model

We reopened each recording, rebuilt its midpoint one recurrent layer at a
time and wrote a single position to a new file. The exporter read **540.92 MB**
of weights, no expert tensors and no historical attention pages. A separate
process used the exported file and original prefix to generate eight steps.

| Reply | Consumed IDs | Export time | Export peak | Exported file | Next predictions |
|---|---:|---:|---:|---:|---:|
| Coding | 63 | 480 ms | 365 MB | 69.47 MB | 8/8 |
| Handover | 79 | 668 ms | 373 MB | 69.50 MB | 8/8 |
| Correction | 134 | 882 ms | 411 MB | 74.97 MB | 8/8 |

[Raw export results](../runs/qwen4/research/rewind/stages.json) · One run
per reply, including opening the source file, staging weights, restoring the
state and saving it. Excludes Python startup. Export peaks cover only the
export process. Continuing a chat still requires the model. These checks
repeat a subset of the 557 positions above.

## Recovery cost

| Reply | Positions | File | Restore | Known tokens one by one | Groups of 32, different state |
|---|---:|---:|---:|---:|---:|
| Coding | 128 | 88.68 MB | 279 ms | 22.46 s | 8.08 s |
| Handover | 160 | 93.53 MB | 480 ms | 34.64 s | 11.67 s |
| Correction | 269 | 115.46 MB | 592 ms | 55.36 s | 17.39 s |

Opening the file and checking its digest took another **61–83 ms** after
model setup. The generation process peaked at **6.52 GB** including capture.
These timings cover recovery of an existing reply.

Each restore time is the median of three trials with the saved file, network
and prefix index already open. The sequential control consumes the same known
token IDs, with vocabulary prediction disabled, starting from the same anchor.
The 32-token control uses the same input and skips the vocabulary head too.
Each control ran once per reply. Load and machine activity affect timing.

- Restoring the state runs no experts and selects no historical KV blocks.
  The first new prediction needs both. The shared prefix index is in memory.
- The verifier hashes every restored state outside the timed interval. The
  independent full-cache checks cover prediction outputs. State digests for
  all interior positions come from uninterrupted disk-backed decoding.
- The reports include file sizes, save and load times, macOS process peaks
  and logical reads. File cache and physical SSD writes are separate.
- Position zero has the first prediction waiting to be consumed. At position
  *j*, exactly *j* generated tokens have been consumed. The next ID is pending.
  An alternate branch replaces that ID before advancing the state.

## Faster repeated restores

The optional [correction index](../experiments/qwen4_lowram/rewind_index.py)
lets the GPU multiply many rows together. That changes rounding. During
indexing we compare the fast FP16 result, rounded to BF16, with the original
decode calculation. Two bits per value say whether to keep the result,
move its bit pattern up or down one, or use a saved 16-bit value. We apply
the corrections **before** the convolution and state update.

| Reply | Extra file | Build | Open index | Original restore | Indexed restore | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| [Coding](../runs/qwen4/research/rewind/coding-indexed.json) | 8.54 MB | 410 ms | 17 ms | 136 ms | 36 ms | 3.75× |
| [Handover](../runs/qwen4/research/rewind/handover-indexed.json) | 10.69 MB | 321 ms | 23 ms | 174 ms | 45 ms | 3.86× |
| [Correction](../runs/qwen4/research/rewind/correction-indexed.json) | 18.03 MB | 507 ms | 27 ms | 501 ms | 117 ms | 4.29× |

- These are paired measurements of **state recovery** with the model and
  files open. Each path got a warmup and six timed restores of the same
  endpoint in alternating order. The table uses medians. Build time excludes
  opening the recording and saving the index (8–11 ms for the save).
- We repeated the same 557 position checks, 554 distinct next predictions
  and 24 changed-branch predictions. All matched. Without corrections the
  fast product changed all 60 recurrent tensors in each final state.
- The indexed recurrent log takes about **190 KB per step**, including
  the original 123 KB inputs. That is 49% smaller than the 374 KB projected
  update log below. The in-memory lookup offsets add 61,440 bytes per step
  at load time. The anchor, sparse suffix and 12.48 GB prefix remain separate.
- Build the extra file if you plan to revisit a reply often. The original
  recording alone is cheaper for one visit. Neither option speeds up
  generation of new text.

```bash
rewind_reply --from "$W/story" --make-index "$W/fast"
rewind_reply --from "$W/story" --index "$W/fast" --after 23 --limit 20
```

## What do we store instead of a snapshot at every token?

A complete recurrent checkpoint is **64,536,592 bytes**. Each new token adds
**122,880 bytes** for 30 BF16 layer inputs, **16,384 bytes** for one extra
history row and **4 bytes** for its ID. Sparse attention adds **23,680 bytes**
per token on average, including one pooled index per group of four. The file
also holds the sparse suffix and IDs from the prefix through the question.

The recorded input to each recurrent layer already contains the effect of
the earlier layers. Recovery can therefore skip the attention and expert
layers. Recompute three projections in groups of up to eight with the pinned
MLX verification kernel. Then replay the original short convolution and
Gated DeltaNet update from the anchor. Slice the saved attention suffix at
the requested position. Only rows up to that position enter the new state.

## How does this compare with other work?

- [GDNShift, section III](https://arxiv.org/html/2611.26153v3) transfers
  projected updates and a final convolution packet between replicas.
  [FrontierReplay](https://arxiv.org/html/2611.26020v1) uses temporary
  projected logs to build checkpoints at expected boundaries during prefill.
- [SuffixReplay](https://arxiv.org/abs/2609.33477) already explores replay
  from hidden inputs, with sparse anchors and approximate recovery. Here
  every layer input is retained for the recorded interval. A full starting
  state and the numerical order of the replay matter for bitwise equality.

We compared log layouts using the same Qwen4 projections on this Mac.
The table counts only the 30 recurrent layers. Each time is the median of
six warm runs to restore their 60 matrix and convolution tensors. It excludes
loading the log, creating it, sparse attention and the extra history window.

| What gets logged | Bytes per step | Coding | Handover | Correction |
|---|---:|---:|---:|---:|
| Projected keys, values, decay and gate | 374,400 | 16 ms | 23 ms | 30 ms |
| Before convolution, QKV and both gate projections | 495,360 | 29 ms | 36 ms | 55 ms |
| BF16 inputs before projection | **122,880** | 221 ms | 296 ms | 424 ms |

- The first layout needs an additional 1,474,560-byte convolution packet from
  the chosen endpoint. We measured it only there. The other two recovered
  every interior position too.
- Keeping inputs reduces the per-step recurrent log by **67%** versus
  projected updates and **75%** versus pre-convolution projections. Recovery
  takes more computation. With the shared anchor, history and sparse suffix
  included, the uncompressed input payload was **35–46% smaller** than the
  pre-convolution alternative.
- If you only need the end of the answer, one final snapshot is smaller
  than any of these files. A token-only log takes far less space when full
  replay is acceptable. The extra bytes buy a choice of where to resume.

These are local control implementations on identical rows. They isolate the
choice of which tensors to log. They do not measure those papers' servers,
network protocol, scheduling, end-to-end throughput or model quality.

## Can a rejected draft corrupt the next turn?

We tried all **35 possible cuts** of two to eight target rows in each
512K chat. A block includes the last confirmed token. Qwen checks each
draft token against its own greedy prediction, keeps the first correction
and discards the remaining inputs. Each query has its own causal mask.
We share the disk read and run at most four query rows per attention call.
A wider unsplit call changed BF16 results in a numerical control on M5.

| Check | Result |
|---|---:|
| Token IDs, hidden rows and full logit digests vs full-cache references | 554/554 |
| Cache comparisons after 158 commits, including 126 forced rejections | 16,116/16,116 tensors |
| Historical KV requested by 946 target rows before sharing | 34.13 GB |
| Historical KV fetched once per distinct block within each pass | 17.08 GB |
| Peak process footprint across the three checks | 6.70 GB |

**This is a correctness test.** We used saved continuations and injected
errors at known positions. The read comparison includes discarded work
on both sides. It measures logical bytes for the same 946 rows. It cannot
predict chat speed, physical SSD traffic or the hit rate of a real drafter.

[Raw checks](../runs/qwen4/research/blocks.json) · Each pass records width,
committed rows, logical bytes per query and shared bytes. The audit binds
the results to the stored target outputs and the single-step state trace.

## Reproduce

Audit the [saved reports](../runs/qwen4/research/rewind) on CPU with Python 3.11+.
The tests recompute reference digests, event counts and byte budgets from the
reports. Only a model rerun can check the underlying tensor comparisons.

```sh
export PYTHONPATH=experiments
python -m qwen4_lowram.rewind_report
python -m qwen4_lowram.block_report
python -m unittest qwen4_lowram.test_rewind qwen4_lowram.test_rewind_index
```

For a full run, follow the [M5 setup and prefix build](qwen4.md#repeat-on-apple-silicon)
through 524,288 positions. Keep the same model path in `M` and checkpoint
directory in `R`. The following commands use a new private work directory.
The files contain recoverable tokens and model state. Only use trusted local files.

```bash
set -e
W=$(mktemp -d)
for name in coding handover correction; do
  args=(--case "$name" --model "$M" --root "$R" --work "$W")
  python -m qwen4_lowram.rewind_probe record "${args[@]}"
  python -m qwen4_lowram.rewind_probe verify "${args[@]}" --output "$W/$name-report.json"
  python -m qwen4_lowram.rewind_chat --model "$M" --root "$R" --at 524288 \
    --from "$W/$name" --make-index "$W/$name-index"
  python -m qwen4_lowram.rewind_probe verify "${args[@]}" --index "$W/$name-index" \
    --output "$W/$name-indexed.json"
  python -m qwen4_lowram.rewind_controls "${args[@]}" --output "$W/$name-control.json"
  python -m qwen4_lowram.rewind_layouts "${args[@]}" --output "$W/$name-layout.json"
done
python -m qwen4_lowram.rewind_stage --model "$M" --root "$R" --work "$W" --output "$W/stages.json"
python -m qwen4_lowram.rewind_report "$W"
python -m qwen4_lowram.block_probe --model "$M" --root "$R" --work "$W" --output "$W/blocks.json"
python -m qwen4_lowram.block_report "$W/blocks.json"
```

The recorder checks the prompt and previous turns against the existing
references. A new checkpoint can have different timing metadata. We compare
the prefix IDs and pooled keys to the reference and bind each saved reply to
its own local checkpoint. The numerical results apply to this checkpoint,
M5 kernel layout, MLX 0.32.5 and tested trajectories.
