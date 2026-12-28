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
- Optional `--mtp` enables experimental paired decoding on turns starting with disk-backed history. It can change predictions.
- Keep the directory private. It contains recoverable tokens and model state in plaintext. Only one process can use a session at a time.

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
