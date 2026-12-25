# Saved benchmark reports

Start with the [benchmark tables](../docs/benchmarks.md) or [check the published numbers](../docs/benchmarks.md#check-the-numbers) without a GPU. JSON files contain measurements and comparisons. Paired `.time` files record process timing and peak memory.

| Experiment | Evidence |
|---|---|
| 1.31M full attention | [Verification](research/attention-1310720.json) · [Reader](research/probe-1310720-after.json) · [RAM](research/probe-1310720-after.time) |
| 4M input and local attention | [Token check](research/inputs-4194304.json) · [Replay checks](continuous.json) · [RAM](continuous.time) |
| Lookup and replay | [Exact ID](comparisons/lookups.json) · [Paraphrases](overnight/semantic-stream.json) · [Known blocks](comparisons/replay.json) |

- [research/](research/) and [overnight/](overnight/) include intermediate builds, independent checks and controls.
- [comparisons/](comparisons/), [dev/](dev/) and [kv_only/](kv_only/) hold paired tests, retrieval checks and cache-only baselines.
- [Conversation benchmarks](../docs/status-memory.md) have separate reproduction steps. Private histories and generated reader answers stay outside Git.

For new runs, write to `results/` or `memory_results/`. Keep the published inputs to the tests unchanged.

[Earlier reports, including retired experiments](https://github.com/enescingoz/kv-rebuild/tree/153b7a2621dc85942a43f899873cfa6dafefa942/runs)
