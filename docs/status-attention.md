# Full attention at 4M · verification status

**Verified on `main` through 1,310,720 tokens.** The [4M local run](method.md) is complete. The full-attention run still needs a complete 28-layer comparison at 4M.

| Check | What the saved evidence covers |
|---|---|
| Input | [All 4,194,304 token IDs](../runs/research/inputs-4194304.json) matched the Python source in order. |
| Full 28-layer build | [1,310,720 positions](../runs/research/seg-1310720.json) · 28.20 GB of packed KV on disk · 1.69 GB peak process memory. [Build time remains unresolved.](full_reference.md#dense-extensions-beyond-the-1m-anchor) |
| Independent check | [56/56 K/V digests](../runs/research/audit-1310720.json) and [262,144 new final hidden rows](../runs/research/hidden-1310720.json) matched. The [reference](../runs/research/audit-1310720.time) took 10,947.30 s and peaked at 2.36 GB. |
| Prompts after 1.31M | [12/12 greedy IDs, 66,048 hidden values and 1,823,232 logits](../runs/research/attention-1310720.json) matched across three prompts. |
| Reader after 1.31M | [2.25 GB peak](../runs/research/probe-1310720-after.time) · [11.31 s median](../runs/research/probe-1310720-after.json) to the first prediction after setup · 121.40 s total · 28.20 GB of logical KV reads per prediction. |
| Full attention at 4M | [Layer 1 checked](attention_checks.md#what-passed-at-4m). Whole-model predictions and peak reader memory remain unverified. |

## What still needs to pass?

1. Extend the [independently built 1M prefix](full_reference.md#two-independent-builds-at-1048576-tokens) in 262,144-token steps. Each [link](../runs/research/chain-1310720.json) reuses checked KV and independently recomputes the new positions. The anchor sampled hidden states. Each extension checks every new final row.
2. Compare all 28 layers and run prompts **after** the complete 4,194,304-token prefix. Check greedy IDs and BF16 hidden and logit digests. Qwen’s configured limit is 131,072. Agreement beyond it does not ensure useful answers.
3. Measure a staged, one-head-at-a-time reader below **5 GB peak process memory**. Report setup, first prediction, total time and bytes read. Allow roughly 90 GB of disk KV plus scratch space and a 24 GB reserve.

[Reproduce the verified milestone](full_reference.md#run-a-checked-build-with-one-command) · [Pause and resume](full_reference.md#pause-and-resume) · [Example checkpoint](../runs/research/inspect-1310720-layer-11.json)

The attention work started from `dev` commit `1d8f3d6cc4cc7364dc307d12ead67c99506ed061`. Keep each build in its own directory. Only its runner should write to those checkpoints.
