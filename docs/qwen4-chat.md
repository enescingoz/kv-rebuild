# Chat with Qwen4 over a saved prefix

Open the [railway log](qwen4.md#repeat-on-apple-silicon) once. Qwen4 can use records from that prefix and the conversation that follows. The CLI streams a single answer as it is generated.

```bash
# Reuse M and R from the build. Pick a checkpoint you have built.
export PYTHONPATH=experiments
python -m qwen4_lowram.chat --model "$M" --root "$R" --at 524288
```

- **Try it.** Ask “Which station did the coral train leave from?” Then ask “What color was that train?” Type `/quit` to finish.
- **Follow-ups.** Each turn appends the new text and reply to the current cache. The model selects historical blocks at all ten sparse layers for each prediction. It carries the other 30 layers' recurrent states forward. No history prefill runs between messages.
- **Session lifetime.** Exiting discards the live suffix and leaves the original checkpoint unchanged. `--output` opts into a plaintext report containing your questions and answers. Use a private path. The report is for verification.
- **Limits.** One conversation per process. Greedy decoding with thinking off. Each reply has a default limit of 256 predictions, including the stop. A reply cut off by the limit still becomes part of the conversation. The model accepts at most 1,048,576 total positions.
- **Timing.** Setup opens the checkpoint. The CLI measures time to the first token from submission, including input tokenization. Decode speed covers visible tokens after the first and excludes the stop. The terminal prints the lifetime peak process footprint in decimal GB. System file cache is separate.

## Memory options

- **Default** · Keep the shared weights and block summaries in memory. Read the expert rows chosen by Qwen4 and fetch selected historical KV blocks from disk.
- **Expert cache** · Add `--expert-slots 80` to keep up to 80 of 256 experts per layer, or `--expert-slots 192` for a larger cache. The panels add 5.66 GB or 13.59 GB respectively when allocated across all 40 layers. These are capacities, separate from total process memory.
- **What gets reused** · The router runs on every token. Keep frequently selected weight rows in their original format. A miss reads the exact row. Questions that need more distinct rows than the panel holds use the ordinary reader for that layer. No answer is cached.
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
