# Saved benchmark reports

Start with the [benchmark tables](../docs/benchmarks.md) or [check the published numbers](../docs/benchmarks.md#check-the-numbers) without a GPU. JSON files contain the results. We keep `.time` logs where a test or a guide uses the process timing or peak memory.

| Experiment | Evidence |
|---|---|
| 2M full attention | [Verification](research/attention-2097152.json) · [Reader](research/probe-2097152-after.json) · [RAM](research/probe-2097152-after.time) · [No replay](research/trace-2097152.json) |
| 4M input and local attention | [Token check](research/inputs-4194304.json) · [Replay checks](continuous.json) · [RAM](continuous.time) |
| Lookup and replay | [Exact ID](comparisons/lookups.json) · [Paraphrases](overnight/semantic-stream.json) · [Known blocks](comparisons/replay.json) |

- [overnight/](overnight/) holds the [stock Qwen reference](overnight/native-reference.json), the [1M build](overnight/million-build.json) used to verify longer runs, and the original retrieval and replay comparisons.
- [research/](research/) holds the [small reproducible run](research/dense-run-small.json), the longer builds and the independent checks.
- [comparisons/](comparisons/), [dev/](dev/) and [kv_only/](kv_only/) hold paired tests, retrieval checks and cache-only baselines.
- [Conversation benchmarks](../docs/status-memory.md) have separate reproduction steps. Private histories and generated reader answers stay outside Git.

For new runs, write to `results/` or `memory_results/`. Keep the published inputs to the tests unchanged.

[Earlier reports, including retired experiments](https://github.com/enescingoz/kv-rebuild/tree/153b7a2621dc85942a43f899873cfa6dafefa942/runs)
