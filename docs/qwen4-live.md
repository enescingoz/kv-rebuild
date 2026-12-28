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

## How memory grows

The first turns use ordinary Qwen4 caches. At the first turn boundary at or above 4,096 positions, the reader moves complete four-token groups to SSD. Later saves append new groups. The reader keeps the pooled index, recurrent states, partial group and current turn in memory. Qwen chooses historical groups at each sparse layer.

Two rotating snapshots store the token tape and model state. Saving rewrites the recurrent state even on a short turn. Two file workers can write concurrently. The next question waits for the commit. An interrupted turn can be lost. The last committed prefix stays intact.

## Check against an uninterrupted cache

```bash
python -m qwen4_lowram.live_check --model "$M"
python -m unittest discover -s experiments/qwen4_lowram -t experiments
```

The comparison starts empty and alternates in-process continuation with checkpoint reloads. Both paths use the same expert loader. It checks greedy IDs, final hidden rows and logits at each prediction. Its memory includes both paths. See [prepared chat](qwen4-chat.md) for the separate 512K benchmark.
