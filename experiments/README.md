# Run an experiment

[MLX setup](../docs/method.md#reproduce) · [Benchmark tables](../docs/benchmarks.md) · [Saved reports](../runs/)

Run commands from the repository root. For chat imports, local search or MCP, start with the [memory package](../docs/memory_system.md).

| I want to… | Start here | Guide |
|---|---|---|
| Check the published full-attention result without a GPU | [attention_evidence.py](attention_evidence.py) | [Read the evidence](../docs/full_reference.md#check-the-published-results) |
| Build a disk-backed KV cache and verify predictions | [dense_run.py](dense_run.py) | [Start with 3,072 tokens](../docs/full_reference.md#run-a-checked-build-with-one-command) |
| See why the active cache can forget a code | [distinguish.py](distinguish.py) | [8K demo](../docs/method.md#reproduce) |
| Archive 4M input IDs and reconstruct sampled states | [check_seek.py](check_seek.py) | [Local replay](../docs/method.md#continuous-audit-and-restart) |
| Compare exact-ID lookup and replay | [compare_lookups.py](compare_lookups.py) · [compare_replay.py](compare_replay.py) | [Paired timings](../docs/replay.md) |
| Search by paraphrase and restore the matching state | [rewind_trial.py](rewind_trial.py) | [Model setup and controls](../docs/semantic_rewind.md) |
| Resume from my own file | [reopen.py](reopen.py) | [Try a short note](#resume-from-a-phrase) |

## Resume from a phrase

After [setup](../docs/method.md#reproduce), try this with fresh output paths. The archive preserves the whole file. The model continues from the end of the selected phrase.

```bash
printf '%s\n' 'The project color is blue. The project starts on Friday.' > results/note.txt
python experiments/reopen.py pack results/note.txt results/notes.qbc
python experiments/reopen.py resume results/notes.qbc --quote ' blue' --steps 4
```

The leading space matters. The example stops at token 5 of 12. If a phrase appears more than once, use `--end 5` or the desired token count instead of `--quote`.

<details>
<summary>Use a disk-backed cache for the same note</summary>

This small example uses the model’s configured context limit of 131,072 positions. The [longer verified run](../docs/full_reference.md) uses a separate builder.

```bash
python experiments/reopen.py precompute results/notes.qbc --dense-cache results/kv
python experiments/reopen.py resume results/notes.qbc --dense-cache results/kv \
  --quote ' blue' --steps 4
```

</details>

<details>
<summary>Find the supporting experiments</summary>

- **Retrieval** · [Exact-key index](indexed_lookup.py) · [Paired readers](paired_decode.py) · [Cache-only completion](query.py)
- **Controls** · [Stock vs local](attention_gap.py) · [Prediction quality](position_quality.py) · [Repeated tokens](value_sharing.py)
- **Disk KV** · [Append a segment](dense_extend.py) · [Read bandwidth](packed_bandwidth.py) · [Layer 1 at 4M](packed_boundary.py) · [Short-window draft](dense_draft.py)

</details>

## Tests

- [Check benchmark tables](../docs/benchmarks.md#check-the-numbers) with Python 3.11+ and the standard library.
- With MLX installed, run `python -m unittest discover -s experiments`. Set `CHECK_MODEL=1` to include checks that load the local Qwen checkpoint.
- Most tests live in [tests/](tests/). The public report checks and the active full-attention tests keep their original paths. [test_native.py](test_native.py) also supplies part of the fixed text for the 8K benchmark.

[Earlier experiments and their original tests](https://github.com/enescingoz/kv-rebuild/tree/153b7a2621dc85942a43f899873cfa6dafefa942/experiments)
