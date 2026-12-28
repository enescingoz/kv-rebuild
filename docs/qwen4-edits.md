# Verified code edits in Qwen4 chat

Qwen can reuse a stretch of the current prompt when it edits a file.
`--edit` proposes up to seven tokens at once. The original Qwen4 target
checks them together and stops at the first disagreement. Only confirmed
tokens and the target's correction reach the terminal or the saved chat.

**3,680 predictions across seven replies matched ordinary decoding.**
That includes stop tokens, final hidden states and full logit digests.
The final cache matched in every comparison. These checks measure
equivalence to the same model. They do not establish whether an edit is correct.

## Speed on one M5 MacBook Air

| Existing tokens | Request | Serial tok/s | Edit tok/s | Edit peak |
|---:|---|---:|---:|---:|
| 0 | Rename a Python attribute | 8.07 | **14.43** | 4.16 GB |
| 0 | Change a compression argument | 5.47 | **13.84** | 4.19 GB |
| 0 | Add docstrings | 8.09 | 13.24 | 4.42 GB |
| 0 | Extract a helper | 8.49 | 11.94 | 4.38 GB |
| 0 | Write a new story | 8.71 | 9.03 | 3.57 GB |
| 524,288 | Rename a Python attribute | 2.99 | **11.51** | 6.82 GB |
| 524,288 | Change a compression argument | 3.60 | **8.73** | 8.25 GB |

- The first two rows use medians of three runs each, alternating which method went first. Other rows are single runs. Peaks are the largest process footprints across repeats. OS file cache is separate.
- Fresh renames ranged from **14.22 to 30.61 tok/s**. The median including prompt and stop was **12.67 tok/s**. For free-form writing, `--mtp` reached **12.41 tok/s** on the same story.
- With 524,288 prior tokens, prompt processing took **14.60 s** and **20.38 s** in edit mode. The two requests read **6.49 and 8.29 GB** of historical KV during decode, down from **13.26 and 15.81 GB** with one token per pass.
- Those are logical KV bytes. The OS can serve many reads from memory. Model weights, other processes and available file cache affect wall time. The two long edit runs also recorded per-layer read traces.
- The long runs used a prepared 12.48 GB synthetic prefix and one unchunked prompt after it. The fresh runs began empty. The chat capacity setting alone never supplies a prefix.

[26 runs](../runs/qwen4/research/code-edits.jsonl) · [Prompts](../experiments/qwen4_lowram/edit_cases.py) · [Verifier](../experiments/qwen4_lowram/paired.py) · [Rollback tests at 512K](qwen4-rewind.md)

## Reusing recent KV blocks

After 524,288 prior tokens, we ran each edit twice with and twice without
a small cache for disk-backed history. The same **1,196 predictions** and
two final cache digests matched the earlier serial runs. Each pair started
in a new process. The second pair reversed the order.

| Edit | KV requested from files, off → on | Blocks reused | Peak, off → on | Decode tok/s, off → on |
|---|---:|---:|---:|---:|
| Rename | 6.49 → **1.83 GB** | 568,282 / 792,085 (71.7%) | 4.97 → 5.41 GB | 16.80, 9.22 → 12.15, 7.81 |
| Change argument | 8.29 → **2.22 GB** | 740,912 / 1,011,729 (73.2%) | 5.29 → 5.42 GB | 7.60, 8.25 → 8.10, 7.24 |

- `--kv-slots 6144` keeps up to 6,144 recently used 8 KiB blocks per sparse layer. It evicts only blocks outside the current selection. A request too large for the cache goes straight to the file.
- Both sides used 128-row tiles for prompt selection. The earlier table used untiled prompts. These peak measurements use the largest process footprint of the two repeats.
- The table counts **logical KV reads during generation** after combining overlapping selections within a pass. Model experts still needed 161.91 GB and 253.59 GB of logical reads. The OS can serve requests from RAM. Across both settings, macOS reported 45.39–78.73 GB of process reads per request including the prompt, and zero process disk writes in that interval. Setup, output files and autosave are separate.
- Fewer file requests did not consistently improve generation speed. This is an optional memory tradeoff. See the [eight runs](../runs/qwen4/research/block-reuse.json).

## When does it help?

[Prompt lookup decoding](https://github.com/apoorvumang/prompt-lookup-decoding)
can propose text copied from the input. The [edit drafter](../experiments/qwen4_lowram/edit_lookup.py)
also learns identifier substitutions from text Qwen has already emitted.
The original input stays unchanged. The draft can be wrong.

On the fresh rename, ordinary decoding needed **484** passes after prefill.
Plain lookup needed **93**. With substitution learning, Qwen needed **63**.
It fetched **155.66 GB** of logical expert weights, down from **198.51 GB**
with plain lookup. All three used the same scratch panel and original shards.
For the story, the draft saved **zero** passes. Keep the option off for
open-ended questions.

[Hybrid Spark](https://arxiv.org/abs/2611.05611) also explores choosing
between draft sources. [Copy-as-Decode](https://arxiv.org/abs/2604.18170)
uses structured editing constraints. Here every emitted token is checked
by unrestricted greedy Qwen4. We did not run those systems on this Mac.

## Reproduce

Use the [MLX environment and pinned Qwen4 checkpoint](qwen4.md#repeat-on-apple-silicon).
For a fresh chat, use `/file PATH` with the edit instruction and code in one file.

```bash
export PYTHONPATH=experiments
M="$HOME/models/Qwen4-35B-A3B-oQ4e-mtp"
D=$(mktemp -d)
python -m qwen4_lowram.live --model "$M" --root "$D/chat" \
  --context 100000 --limit 1024 --edit --workers 16 --expert-slots 0 --io
```

Repeat the first comparison in separate processes. For the long runs,
add `--root "$R"` to each benchmark command, where `R` contains the
[524,288-token prefix](qwen4.md#repeat-on-apple-silicon).

```bash
for method in serial lookup edit; do
  python -m qwen4_lowram.edit_bench --model "$M" --case rename --method "$method" \
    --slots 0 --output "$D/$method.json"
done
python -c 'import json,sys; [print(json.dumps(json.load(open(p)))) for p in sys.argv[1:]]' \
  "$D"/{serial,lookup,edit}.json > "$D/check.jsonl"
python -m qwen4_lowram.edit_report "$D/check.jsonl"
```

For the block reuse pairs, use the same prepared history in each process.
Leave the serial results for both cases in the audit alongside the new rows.

```bash
for task in rename validation; do
  for slots in 0 6144 6144 0; do
    output=$(mktemp -d "$D/reuse-XXXXXX")
    python -m qwen4_lowram.edit_bench --model "$M" --root "$R" --case "$task" \
      --method edit --slots 0 --tile 128 --kv-slots "$slots" --output "$output/run.json"
  done
done
```

Use `--case validation`, `docs`, `rewrite` or `story` for the other requests.
The MTP control used `--method mtp --slots 32`. Decoding speed counts visible
tokens after the first and ends at the last visible token. Prompt time,
the final stop, setup and saving are excluded. Both methods hash every
prediction and stream text to an in-memory sink. No target answer is supplied.

Audit the saved results on CPU with Python 3.11+.

```bash
PYTHONPATH=experiments python3 -m qwen4_lowram.edit_report
PYTHONPATH=experiments python3 -m unittest qwen4_lowram.test_edit_lookup
```
