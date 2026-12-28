# Chat with Qwen4 over a saved prefix

For an empty chat that saves new turns, use [live mode](qwen4-live.md).

Open the [railway log](qwen4.md#repeat-on-apple-silicon) once. Qwen4 can use records from that prefix and the conversation that follows. The CLI streams one answer at a time. The command below uses the same settings as the three measured chats.

```bash
# Reuse M and R from the build. Pick a checkpoint you have built.
export PYTHONPATH=experiments
python -m qwen4_lowram.chat --model "$M" --root "$R" --at 524288 \
  --mtp --mtp-head dual --expert-slots 32 --scratch-mib 384 --workers 4
```

- **Try it.** Ask “Which station did the coral train leave from?” Then ask “What color was that train?” Type `/quit` to finish.
- **Follow-ups.** Each turn appends the new text and reply to the current cache. The model selects historical blocks at all ten sparse layers for each prediction. It carries the other 30 layers' recurrent states forward. No history prefill runs between messages.
- **Session lifetime.** Exiting discards the live suffix and leaves the original checkpoint unchanged. `--output` opts into a plaintext report containing your questions and answers. Use a private path. The report is for verification.
- **Limits.** One conversation per process. Greedy decoding with thinking off. Each reply has a default limit of 256 predictions, including the stop. A reply cut off by the limit still becomes part of the conversation. The model accepts at most 1,048,576 total positions.
- **Timing.** Setup opens the checkpoint. The CLI measures time to the first token from submission, including input tokenization. Decode speed covers visible tokens after the first and excludes the stop. The terminal prints the lifetime peak process footprint in decimal GB. System file cache is separate.

## Three chats at 512K

**771/771 predictions** matched the full-cache control, including the hidden and logit digests. Each run started at 524,288 positions in a new process and peaked at **7.14 GB**. All three reused the same saved railway log. Its KV and related checkpoint data occupy [12.48 GB on disk](qwen4-readers.md#memory-at-512k).

| Conversation | Matching steps | Long reply | Decode | Whole session | Median first token | KV per output token¹ |
|---|---:|---:|---:|---:|---:|---:|
| [Handover](../runs/qwen4/524288/chat/joint/handover.json) | 176/176 | 160 tokens | 11.38 tok/s | 7.73 tok/s | 1.82 s | 44.16 → 31.69 MB |
| [Python](../runs/qwen4/524288/chat/joint/coding.json) | 166/166 | 127 tokens | 10.71 tok/s | 7.48 tok/s | 1.61 s | 39.54 → 29.75 MB |
| [Correction](../runs/qwen4/524288/chat/joint/correction.json) | 429/429 | 268 tokens | 10.04 tok/s | 8.45 tok/s | 1.42 s | 38.92 → 29.45 MB |

- **Decode** measures the longest visible reply after the first token. **Whole session** includes every question and reply, excluding setup and user think time. These are three observations on one Mac. Predictions include stops. The handover reached its reply limit.
- ¹ The model can check two candidate positions together. It reads a block once if both positions request it. The table compares the sum of both requests with their union, including rejected drafts. These counts exclude weights and OS caching.
- **Repeat** with `--mtp --mtp-head dual --expert-slots 32 --scratch-mib 384 --workers 4 --measure --output "$R/session.json"`. Pass each report’s `prompt` fields in order with `--prompt`. The reply limits are 160, 192 and 320, respectively.
- **Audit** the saved results without a model using `PYTHONPATH=experiments python -m unittest qwen4_lowram.test_rounds`. The results cover three conversations. On a [separate recall test](qwen4-questions.md), both readers answered 11 of 14 questions correctly.

## Chat with a local text file

Use the [same model and Python setup](qwen4.md#repeat-on-apple-silicon). Pick an empty, private directory for each document. The saved token IDs can reproduce the original text.

```bash
export PYTHONPATH=experiments
R="$HOME/.cache/kv-rebuild/notes"
python -m qwen4_lowram.build --model "$M" --root "$R" --file notes.txt --grouped
python -m qwen4_lowram.chat --model "$M" --root "$R" --index fused --expert-slots 32 --scratch-mib 384
```

- **First run** · Read the entire UTF-8 file as ordinary text. The prefix includes 16 chat tokens and up to three separating line breaks so the last four-token block is complete. The builder accepts 4,096 to 1,000,000 framed positions and refuses to truncate. It reserves 50 GB of free disk by default.
- **Later** · Run only the chat command to reopen the document. An interrupted build resumes at the last checkpoint with the same file. Changed input needs a new directory.
- **Restore** · `python -m qwen4_lowram.document --model "$M" --root "$R" --output recovered.txt` verifies the original bytes and writes to a new path. Check with `cmp notes.txt recovered.txt`.
- **Privacy** · The archive contains recoverable text. Keep it private. The chat process discards new turns on exit unless you ask for a transcript with `--output`.

## Four turns at 524,288 tokens

The model found Portland in the log, repeated a new shift code, drafted a handover and remembered the code after the handover hit its 160-token limit. **All 176 predictions** in each run matched the [full-cache reference](../runs/qwen4/524288/chat/reference.json), including every hidden row and logit digest. The [audit](../runs/qwen4/524288/chat/audit.json) covers this conversation. The [harder recall test](qwen4.md) includes missed answers.

| Reader · expert slots per layer | Peak RAM | First token¹ | Long reply² | 95th percentile gap | Whole chat³ |
|---|---:|---:|---:|---:|---:|
| [Stock index · 0](../runs/qwen4/524288/chat/base.json) | 4.03 GB | 2.52 s | 3.19 tok/s | 429 ms | 2.67 tok/s |
| [Fused index · 0](../runs/qwen4/524288/chat/index.json) | **4.03 GB** | **2.41 s** | 4.03 tok/s | 350 ms | **3.20 tok/s** |
| [Fused index · 80](../runs/qwen4/524288/chat/s80.json) | 9.68 GB | 4.54 s | **4.25 tok/s** | **318 ms** | 2.75 tok/s |
| [Fused index · 192](../runs/qwen4/524288/chat/s192.json) | 17.04 GB | 5.61 s | 0.41 tok/s | 5,200 ms | 0.37 tok/s |

1. Median time from submission across four turns. Each row used a fresh process on the same 32 GB M5. Setup and building the prefix are separate.
2. 159 intervals between 160 visible tokens in the third reply. One stream, one run per configuration, in table order. Short answers and stop tokens do not enter this rate.
3. All 173 visible tokens divided by the sum of the four reply times, including questions and stops. No typing time.

**Why more RAM can hurt.** With 192 slots, file requests for expert weights fell from 566.23 to 13.19 MB per decode step. The Mac was also under memory pressure during this run. The long gaps make the larger configuration a poor choice here. OS caching, other apps and available RAM can change these timings.

**How much does speed vary?** Three more runs used `--index fused --expert-slots 32 --scratch-mib 384`. Decode reached [5.80](../runs/qwen4/524288/chat/repeat/1.json), [3.46](../runs/qwen4/524288/chat/repeat/2.json) and [3.69](../runs/qwen4/524288/chat/repeat/3.json) tok/s. All three matched the same 176 predictions and peaked at 6.54 GB. The median was **3.69 tok/s**. The fastest run alone overstates repeatable performance.

<details>
<summary>Repeat the four turns and check the predictions</summary>

Use a new output location for each run. Change the index and slot count to match the table. All four configurations can use the same reference if their predictions agree.

```bash
python -m qwen4_lowram.chat --model "$M" --root "$R" --at 524288 \
  --limit 160 --workers 4 --index fused --expert-slots 0 \
  --measure --output "$R/live.json" \
  --prompt "What was the departure station for the coral train? Output its name only." \
  --prompt "My shift code is KITE-742. Remember it for this conversation. Reply with just the code." \
  --prompt "Write a 160-word handover for the next dispatcher. Start with my shift code and the station you named earlier. Then explain how to read the times, city pairs, platforms and status notes in this log. Use plain English, with no introduction." \
  --prompt "What was my shift code? Answer with the code alone."
python -m qwen4_lowram.reference --model "$M" --root "$R" \
  --verify "$R/live.json" --output "$R/live-ref.json"
python -m qwen4_lowram.audit --root "$R" --query "$R/live.json" --reference "$R/live-ref.json"
python -m qwen4_lowram.chat_report "$R/live-ref.json" "$R/live.json"
```

Run `PYTHONPATH=experiments python -m unittest qwen4_lowram.test_chat_report` to check the saved transcripts and timing calculations offline.

</details>

## Checking two tokens together

**Use ordinary decoding for the reference path.** The optional `--mtp` mode lets Qwen4 propose a second input, checks both positions together, and discards the second output when the guess was wrong. It uses the checkpoint's own weights. The first version exposed a rounding difference on a separate conversation.

| Same four turns at 524,288 tokens · execution order | Peak RAM | Median first token | Long reply | Reference matches |
|---|---:|---:|---:|---:|
| [Paired](../runs/qwen4/524288/chat/paired/a1.json) | 7.08 GB | 1.82 s | 10.19 tok/s | 176/176 |
| [Ordinary](../runs/qwen4/524288/chat/paired/b1.json) | 6.56 GB | 0.97 s | 10.88 tok/s | 176/176 |
| [Paired repeat](../runs/qwen4/524288/chat/paired/a2.json) | 7.19 GB | 1.63 s | 8.71 tok/s | 176/176 |

- **Repeat** the four prompts above with `--index fused --expert-slots 32 --scratch-mib 384`. Add `--mtp` for the paired runs. The 10.88 tok/s result is one observation. Earlier repetitions of the same ordinary setup ranged from 3.46 to 5.80 tok/s.
- **Work per reply** fell from 159 target passes after the first token to 93 paired passes. They checked 185 positions, including rejected ones. This did not improve wall time in these runs.
- **Separate coding test** · [Ordinary chat](../runs/qwen4/524288/chat/paired/coding.json) matched all 166 steps in the [reference](../runs/qwen4/524288/chat/paired/coding-reference.json). The [paired attempt](../runs/qwen4/524288/chat/paired/coding-drift.json) changed the hidden and logit digests at prediction 25 of the third turn. The code text stayed the same, but the next answer changed. The [offline test](../experiments/qwen4_lowram/test_rounds.py) rejects this transcript.
- **After the fix** · Computing the shared expert gate once per position restored [166/166 matches](../runs/qwen4/524288/chat/paired/coding-fixed.json), including every hidden and logit digest. One scalar in layer 32 had rounded differently in the paired projection. Rechecking the [handover](../runs/qwen4/524288/chat/paired/handover-fixed.json) gave 176/176 matches. That makes 342 matching steps across two conversations. Broader equivalence is still open.

## Six turns with a correction

Qwen4 found Oxford at 10:51 in the 512K railway log. A user then changed a locker from `V-804` to `Ü-129`. After a 268-token reply, the model gave the new ID and recalled both IDs on the next turn. It also answered a two-word request with 105 tokens.

- [Ordinary chat](../runs/qwen4/524288/chat/correction/ordinary.json) and [paired verification](../runs/qwen4/524288/chat/correction/checked.json) matched the [full-cache control](../runs/qwen4/524288/chat/correction/reference.json) on **429/429 predictions**, plus all hidden and logit digests. [Archive audit](../runs/qwen4/524288/chat/correction/audit.json)
- The six-bit output head can read the same weights for two positions. `--mtp --mtp-head dual` uses this kernel. `--mtp --mtp-head audit` also runs two original projections and fails on any bit difference. Here it checked 243 pairs, including 63 discarded positions. The default `--mtp-head split` keeps separate calls.
- To repeat, pass the six `prompt` values from the ordinary report in order with `--limit 320 --at 524288 --workers 4 --expert-slots 32 --scratch-mib 384`. Use `--index native` for the control or `--mtp --mtp-head audit` for the paired check. Use a distinct `--output` path for each run.

## Reusing weights between questions

With 64 expert slots per layer, a question can call more experts than fit in the cache. `--warm-prompts` copies the rows already in memory, reads the rest and fills empty slots with the most frequently used rows. Qwen4 still selects the experts.

| Four-turn run at 512K | Prompt weights requested from files | Median time to first token | Long reply |
|---|---:|---:|---:|
| [Off](../runs/qwen4/524288/chat/prompts/before.json) | 20.90 GB | 1.92 s | 6.80 tok/s |
| [On](../runs/qwen4/524288/chat/prompts/on.json) | 13.83 GB | 2.02 s | 6.68 tok/s |
| [On again](../runs/qwen4/524288/chat/prompts/rerun.json) | 13.83 GB | 1.86 s | 6.76 tok/s |
| [Off again](../runs/qwen4/524288/chat/prompts/after.json) | 20.90 GB | 1.80 s | 7.85 tok/s |

- **34% fewer requested bytes** across all four prompts. The OS may serve reads from its file cache. The extra copies cost time and the timings show no consistent speedup.
- All four runs matched **176/176** predictions, hidden rows and logit digests. Peak process memory ranged from 8.82 to 8.85 GB.
- Repeat the four prompts above in fresh processes with `--index fused --expert-slots 64 --scratch-mib 384`. Add `--warm-prompts` for the middle two runs.

## Memory options

- **Default** · Keep the shared weights and block summaries in memory. Read the expert rows chosen by Qwen4 and fetch selected historical KV blocks from disk.
- **Expert cache** · Add `--expert-slots 80` to keep up to 80 of 256 experts per layer, or `--expert-slots 192` for a larger cache. The panels add 5.66 GB or 13.59 GB respectively when allocated across all 40 layers. These are capacities, separate from total process memory.
- **What gets reused** · The router runs on every token. Keep frequently selected weight rows in their original format. A miss reads the exact row. Questions that need more distinct rows than the panel holds use the ordinary reader for that layer. No answer is cached.
- **Scratch space** · `--scratch-mib` lets MLX retain temporary buffers for reuse. It defaults to 16 MiB. It limits reusable buffers only, and the process peak includes them.
- **Index scoring** · `--index fused` uses the [M5 kernel](qwen4-readers.md#single-token-index-check). `--index audit` runs both scorers for correctness checks.
- **Measurements** · Add `--measure --output "$R/session.json"` to include disk reads and device-wide GPU activity. Avoid recording private sessions.

## Three-turn check

At 65,536 tokens, Qwen4 answered **Portland**, then **Coral**, then **PORTLAND**. The full-cache reference preserved the same conversation across turns. All ten predictions, 2,483,200 logits and 81,920 hidden values matched. The timing includes contention from an independent prefix job.

[Streamed output](../runs/qwen4/65536/chat/query.json) · [Full-cache control](../runs/qwen4/65536/chat/reference.json) · [Audit](../runs/qwen4/65536/chat/audit.json)

```bash
python -m qwen4_lowram.chat --model "$M" --root "$R" --at 65536 \
  --limit 8 --index audit --output "$R/chat.json" \
  --prompt "What was the departure station for the coral train? Output its name only." \
  --prompt "What color was that train? Answer with just the color." \
  --prompt "Write the station name you gave earlier in uppercase. Only the name."
python -m qwen4_lowram.reference --model "$M" --root "$R" \
  --verify "$R/chat.json" --output "$R/chat-ref.json"
python -m qwen4_lowram.audit --root "$R" --query "$R/chat.json" --reference "$R/chat-ref.json"
```

The reference recomputes each reply with every historical KV row available and all experts for the current layer. It tokenizes the turn delimiters from their literal spellings and checks the predicted IDs, hidden rows and logits at every step. The input prefix is shared and checked separately in the [prefix experiment](qwen4.md#what-matched).
