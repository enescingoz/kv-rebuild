# Start Qwen4 with an empty conversation

Experimental terminal chat on the [tested M5 and MLX setup](qwen4.md#repeat-on-apple-silicon).
No document, prebuilt history or dummy tokens needed. The 524,288-position
limit includes chat formatting, prompts and answers. It is a capacity setting.

From the repository root, run this command again to resume the same conversation.
Use a different empty directory for a separate session.

```bash
export PYTHONPATH=experiments
M="$HOME/models/Qwen4-35B-A3B-oQ4e-mtp"
python -m qwen4_lowram.live --model "$M" --root .local-artifacts/chat-one
```

- Type a question and press Enter. Type `/quit` to exit.
- Every completed turn is saved automatically. A cutoff preserves the last predicted token so the next turn consumes it once.
- Add `--verify` to check every persisted KV block and pooled index on reopen. This reads the whole history from disk. Ordinary reopen checks the current snapshot and file sizes.
- Optional `--mtp` enables experimental paired decoding from the first reply. The target model checks one proposed token at a time. Speed varies and numerical differences remain possible. Omit the flag for ordinary decoding.
- For a file rewrite, try [verified code edits](qwen4-edits.md) with `--edit --expert-slots 0 --workers 16`. Choose one of `--edit` and `--mtp`.
- [Compact autosaves](qwen4-saves.md) are optional. `--compact-saves` reduced process writes by 83–89% in two five-turn tests. Reopening takes longer.
- For disk-backed history, [`--kv-slots 6144`](qwen4-edits.md#reusing-recent-kv-blocks) keeps up to 480 MiB of recently used blocks across ten sparse layers. It cut repeated KV file requests in two edit tests. Extra memory and copying can slow the reply. Default is off.
- Add `--io` to measure macOS process reads and writes for each reply and autosave separately. The operating system can delay accounting. Logical writes, device writes and swap are separate and should not be added together.
- Use `--context 100000` to cap the combined history, prompt and reply budget at 100,000 tokens. This does not populate the history.
- Keep sessions, input files and transcripts in `.local-artifacts/` or outside the checkout. Saved token IDs can recover the original text. Git ignores `.local-artifacts/`, but a custom output filename elsewhere may be tracked.
- Only one process can use a session at a time.

## Rewind a recorded answer

[Record and fork a reply](qwen4-rewind.md#try-a-fork) in a separate directory.
Use `--export-live` to start a new terminal conversation from an earlier token.
The original chat stays intact.

## Send a long message

- Copy text including your question, then type `/paste` and press Enter. This reads the macOS clipboard once. Avoid pasting multiline text directly into a line-oriented terminal.
- Alternatively, type `/file ~/Documents/notes.txt` to submit a UTF-8 file as one message. You can ask a follow-up afterward.
- The reader frames the message once, processes up to 2,048 tokens per chunk and reduces chunk size as history grows. New text still needs model processing. A long first message can take minutes or longer.
- The reply limit defaults to 256. The reader rejects a message if there is insufficient room for the entire message and reply budget. The disk check reserves 2 GB beyond estimated new KV. Allow extra room for system use.
- A chunk can write provisional blocks to SSD. Only the completed reply commits them. If interrupted, reopen the session and resend the unfinished message.

## How memory grows

The first turns use ordinary Qwen4 caches. At the first chunk or turn boundary at or above 4,096 positions, the reader moves complete four-token groups to SSD. Later saves append new groups. The reader keeps the pooled index, recurrent states, partial group and current chunk in memory. Qwen chooses historical groups at each sparse layer.

Two rotating snapshots store the token tape and model state. Saving rewrites the recurrent state even on a short turn. Two file workers can write concurrently. The next question waits for the commit. An interrupted turn can be lost. The last committed prefix stays intact.

## Check against an uninterrupted cache

```bash
python -m qwen4_lowram.live_check --model "$M"
python -m unittest discover -s experiments/qwen4_lowram -t experiments
```

The comparison starts empty and alternates in-process continuation with checkpoint reloads. Both paths use the same expert loader. It checks greedy IDs, final hidden rows and logits at each prediction. Its memory includes both paths. See [prepared chat](qwen4-chat.md) for the separate 512K benchmark.


## Early live checks

On the M5 Air, the ten-turn check passed through 8,553 positions with five reloads. **28/28** greedy tokens, hidden digests and logit digests matched, including after the first spill. The reference retains ordinary Qwen4 caches and shares the expert reader. These checks use ordinary greedy decoding.

In a separate single-message check, a fresh session read 8,288 framed tokens and returned a code from the beginning. A second process reopened the chat and returned the same code. Time to first token after setup was 49.27 seconds for ingestion and 1.36 seconds for the short follow-up. Process peaks were 5.85 and 6.12 GB respectively. The follow-up used `--mtp`. These are single observations, with another check running during part of ingestion. System file cache is excluded.

### Extend a conversation after restart

The next synthetic message added 34,319 framed tokens to the 8,331 positions above. Qwen answered with the code from the beginning. A further process reopened the session and included the same code in a story. The final tape held **42,813 positions** plus a pending prediction. Both input files were recovered byte for byte from the token tape, and all committed disk spans passed checksum verification.

| Step | Setup | First token after setup | Decode | Peak process |
|---|---:|---:|---:|---:|
| Add 34,319 positions and ask for code | 1.04 s | 274.76 s | 2.48 tok/s | 5.89 GB |
| Restart and generate a story with MTP | 2.54 s | 2.09 s | 5.80 tok/s | 6.20 GB |

Single runs with synthetic data. The short code answer is a poor speed benchmark. The story hit the 128-token limit. Only the smaller ten-turn check above ran a parallel full-cache control. The 512K live capacity still needs a growth test.

To repeat with the same inputs, use a new directory and the environment above. Run each command from the repository root.

```bash
D=$(mktemp -d)
export D
python - <<'PY'
import os
from pathlib import Path
d = Path(os.environ["D"])
(d / "one").write_text("The access code is JUNO-529.\n" + " silver river blue sky" * 2060 + "\nWhat was the access code? Answer with the code alone.")
(d / "two").write_text("Another day.\n" + "".join(f"Station {i} has a silver bell.\n" for i in range(2950)) + "\nWhat was the original access code? Answer with the code alone.")
PY
live_chat() { python -m qwen4_lowram.live --model "$M" --root "$D/chat" "$@"; }
printf '/file %s/one\n/quit\n' "$D" | live_chat --limit 16
live_chat --verify --mtp --prompt 'What was the access code again? Give a one sentence answer.' --limit 30
printf '/file %s/two\n/quit\n' "$D" | live_chat --verify --limit 16
live_chat --verify --mtp --prompt 'Write a 120 word short story about a station incorporating our access code.' --limit 128
```

### One 100,000-token message

A separate empty chat processed **99,977 document IDs plus 23 framing IDs**. The first line held the code. Qwen returned `CORAL-724` both on first ingestion and after a process restart. All saved spans passed verification. Decoding the original document IDs reproduced the UTF-8 file byte for byte.

| Run | Setup | First token after setup | Peak process |
|---|---:|---:|---:|
| Empty chat, single file | 1.40 s | 1,031.25 s | 5.95 GB |
| Restart with full disk verification and MTP | 4.02 s | 1.90 s | 6.26 GB |

This is one synthetic fact in repetitive text. The test exercises the file path and persistence. It does not measure general recall or compare logits against a 100K reference.

Repeat after setting `M` and `PYTHONPATH` as above.

```bash
D=$(mktemp -d)
export D M
python - <<'PY'
import os
from pathlib import Path
from qwen4_lowram.corpus import encoder, START, END
enc = encoder(Path(os.environ["M"]))
body = "The project approval code is CORAL-724.\n" + "".join(
    f"Item {i} passed the green gate.\n" for i in range(11500)
)
q = "\nWhat is the project approval code? Reply with the code alone."
n = 100000 - len(START) - len(END) - len(enc.encode_ordinary(q))
text = enc.decode(enc.encode_ordinary(body)[:n]) + q
assert len(enc.encode_ordinary(text)) == 99977
(Path(os.environ["D"]) / "message").write_bytes(text.encode())
PY
printf '/file %s/message\n/quit\n' "$D" | python -m qwen4_lowram.live --model "$M" --root "$D/chat" --limit 18
python -m qwen4_lowram.live --model "$M" --root "$D/chat" --verify --mtp --prompt 'Which approval code did I mention? Reply with the code alone.' --limit 20
python - <<'PY'
import os
from pathlib import Path
from qwen4_lowram.corpus import encoder, START
from qwen4_lowram.live import restore
d = Path(os.environ["D"])
enc = encoder(Path(os.environ["M"]))
_, tape, _, _ = restore(d / "chat", None, verify=True)
assert enc.decode_bytes(tape[len(START):len(START)+99977]) == (d / "message").read_bytes()
PY
```

A third process reopened the same conversation without the full disk scan. Setup took 1.96 seconds. The story reached the 180-token cap and included the original code. First token took 3.14 seconds after setup, subsequent visible tokens ran at **5.20 tok/s**, and peak process memory was **6.49 GB**. This left 100,259 cached positions.

```bash
python -m qwen4_lowram.live --model "$M" --root "$D/chat" --mtp --prompt 'Write a detailed short story about a detective looking for the approval code, including the actual code and the gate colour. Use about 120 words.' --limit 180
```

## Parallel reads during generation

Live mode defaults to 12 workers. With at least 12 workers and fewer missing experts than workers, each expert's gate, up and down projections can load independently into the same buffers. The cache still holds at most 32 experts per layer.

[Four runs](../runs/qwen4/live/readers.jsonl) used the 100,259-position session above. Each process generated the same 80 predictions with MTP. The combined digest covers greedy IDs, hidden rows and logits. This compares reader settings only.

| Workers | Decode runs (tok/s) | Mean | Highest process peak |
|---|---|---:|---:|
| 4 | 4.92, 4.27 | 4.59 | 6.236 GB |
| 12 | 5.74, 4.97 | 5.36 | 6.250 GB |

The observed gain was 16.6% on this prompt. File caching and other activity affect speed. The 20–30 tok/s target remains open.

Use the same session after the story above. Benchmark mode skips saving, accepts one short prompt and prints a JSON summary after the answer.

```bash
for w in 12 4 4 12; do
  python -m qwen4_lowram.live --model "$M" --root "$D/chat" --mtp --workers "$w" --benchmark --limit 80 --prompt 'Continue the detective story in 200 words. Explain the significance of the approval code.'
done
```

### Expert cache size at 100K

Use `--expert-slots 16`, `24` or `32` (default) to control how many routed experts stay in memory per layer. Repeat the benchmark above with 16 workers and slot counts 16, 32, 32, 16 in that order.

| Slots | Mean decode | Highest process peak | Logical expert reads per run |
|---|---:|---:|---:|
| 16 | 4.86 tok/s | 5.12 GB | 27.55 GB |
| 32 | 4.93 tok/s | 6.25 GB | 20.67 GB |

[All four runs](../runs/qwen4/live/slots.jsonl) matched the prior 80-prediction digest. The smaller setting saved 1.13 GB at the cost of more reads. The store counter covers the prompt and generation after loading the model and optional draft head. It excludes KV reads and can include data served from the OS file cache. It cannot measure physical SSD traffic. Two trials per setting are insufficient to establish a speed advantage.

## Fresh paired decoding check

Start from an empty directory for each run. The benchmark leaves the chat unchanged.

```bash
for mode in paired ordinary; do
  set --
  if [ "$mode" = paired ]; then set -- --mtp; fi
  python -m qwen4_lowram.live --model "$M" --root "$(mktemp -d)" "$@" \
    --benchmark --context 100000 --workers 16 --limit 128 \
    --prompt 'Write a 200-word story about a detective investigating an abandoned railway station.'
done
python -m qwen4_lowram.live_check --model "$M" --paired
```

The [first two runs](../runs/qwen4/research/fresh.jsonl) started at zero tokens.
Paired decoding ran first at 8.77 tok/s and 5.88 GB peak versus ordinary decoding
at 8.36 tok/s and 5.24 GB. The digest over all 128 IDs, hidden rows and logits
matched. The extra memory and modest difference in a single trial make this an
opt-in experiment. A separate two-process restart check with a 64-token cutoff
and a follow-up about the detective's name matched all 104 saved tensors.

The last command compares a persistent session with uninterrupted resident
decoding, including turns across both attention and storage transitions.
Before the sparse threshold the verifier uses the runtime's causal pair path.
In resident sparse mode it processes attention in token order while sharing
expert loads. Disk-backed turns continue to use the joint KV reader.

The ten-turn check reached 8,555 positions and matched all 39 predictions,
including the final code, across five checkpoint reloads.
