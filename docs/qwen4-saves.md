# Smaller Qwen4 autosaves

`--compact-saves` trades a little restart time for fewer writes on short
turns. It leaves the model and the conversation unchanged. This experiment
targets frequent local saves on one Mac, with one writer per session.

## What changed on disk?

| Starting history | Regular saves | Compact saves | Fewer writes | Reopen · regular → compact | Matched predictions |
|---|---:|---:|---:|---:|---:|
| [Empty chat](../runs/qwen4/research/live/journal-0.json) | 339.90 MB | 38.14 MB | **88.8%** | 38 → 171 ms | 86/86 |
| [491,520 tokens](../runs/qwen4/research/live/journal-491520.json) | 342.09 MB | 57.61 MB | **83.2%** | 212 → 1,276 ms | 231/231 |

- **Five turns per row.** Each side saved and reopened the chat after every reply. All ten pairs matched on the token tape, pending ID, prediction digests, recurrent state and sparse cache. We also checked the committed disk spans.
- **Writes** are sums of macOS process disk-write counter changes during the five saves. The corresponding file bytes including manifests were 339.87 → 38.11 MB and 340.84 → 56.36 MB. System swap, file cache and SSD-internal writes are separate. These numbers cannot predict drive lifetime.
- **Reopen** is the median with model weights loaded, using the normal restart check. Final full verification ran outside that timing. Median save time was 54 → 96 ms and 112 → 323 ms respectively.
- Both runs used Qwen4-35B-A3B, MLX 0.32.5 and 16 file workers on the same M5 Air. Each used a serial control. The compact side included a draft-head turn and an edit turn. Both saved the same states. Replies had a 64-token limit and some hit it. This checks fidelity, not answer quality.
- These are short sequences. A long message, a format transition or a full log can still trigger a regular snapshot. Building a new long context still requires processing and writing the new history.

## Try it

Start from the [MLX setup](qwen4.md#repeat-on-apple-silicon). Use an empty
directory and run the command again to resume.

```bash
export PYTHONPATH=experiments
M="$HOME/models/Qwen4-35B-A3B-oQ4e-mtp"
python -m qwen4_lowram.live --model "$M" --root .local-artifacts/compact-chat \
  --workers 16 --context 100000 --compact-saves --io
```

- `--io` displays process reads, writes and logical writes for generation and saving separately. The OS can delay attribution. Never add the two write counters.
- Sessions contain recoverable text. Keep them private. Older readers cannot open a version 3 log. To return to regular snapshots, use this version without `--compact-saves` and finish a turn.
- The normal autosave stays the default. Prefer it if you reopen often and want the shortest restart time.

## How recovery works

Qwen4 has 30 recurrent layers. A routine save rewrites about 64.5 MB of
state even after a short exchange. The [turn log](../experiments/qwen4_lowram/live_journal.py)
keeps one recent snapshot or starts from an empty state. It records the
BF16 input to each recurrent layer, the extra history window, token IDs
and new sparse keys and values. A rejected draft suffix never enters the log.

The writer repeats only the recurrent updates and compares every resulting
matrix and convolution window bit for bit. A difference triggers a full save.
The reader checks file hashes and verifies a digest of the rebuilt snapshot.
Changing the model or runtime can prevent exact recovery. Keep the original
environment for saved sessions.

A log contains at most 16 turns and 512 new positions. Turns above 320
positions, multi-chunk questions and the first transition to disk use full
snapshots. Once a replacement snapshot is committed, obsolete entries are
removed. The previous commit remains usable if a save fails before publication.

## Scope and related work

[ReplaySSM](https://arxiv.org/abs/2610.13778) keeps recent inputs for
inference. [GDNShift](https://arxiv.org/abs/2611.26153) logs updates for
migration. [Gandalf](https://arxiv.org/abs/2610.30791) and
[SARIA](https://arxiv.org/abs/2610.31169) manage which cached blocks
reach SSD. We measured a different cost here. How much does it take to
save **every completed turn** and recover the exact local model state?
Our baseline is the existing KV Rebuild snapshot writer on the same machine.

## Check the results

Use Python 3.11 or later for the CPU audit.

```bash
PYTHONPATH=experiments python3 -m qwen4_lowram.journal_report
PYTHONPATH=experiments python3 -m unittest qwen4_lowram.test_live_journal
```

To repeat the model runs, keep the output on the same APFS volume as the
[prepared prefix](qwen4.md#repeat-on-apple-silicon). The long test requires
its 491,520-position checkpoint and preceding reports. It uses temporary,
private copy-on-write clones. It refuses to fall back to copying the whole
archive. The fresh test needs only the model.

```bash
D=$(mktemp -d .local-artifacts/save-check-XXXXXX)
python -m qwen4_lowram.journal_bench --model "$M" --output "$D/fresh.json"
python -m qwen4_lowram.journal_bench --model "$M" --root "$R" \
  --prefix 491520 --output "$D/long.json"
python -m qwen4_lowram.journal_report "$D/fresh.json" "$D/long.json"
```
