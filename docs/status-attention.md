# Full attention at 4,194,304 positions

Starting `dev` commit on `goal/full-attn-4m` is `1d8f3d6cc4cc7364dc307d12ead67c99506ed061`.

## Snapshot at 15:02 UTC on 25 December 2026

| Check | Last completed milestone |
| --- | --- |
| Lossless input recovery | [4,194,304 of 4,194,304 IDs](../runs/research/inputs-4194304.json) matched freshly tokenized Python source in order. The archive uses 2,930,444 bytes. [Input check](full_reference.md#verify-the-4m-input-without-a-model-forward-pass) took 10.50 s. |
| Dense K/V built across 28 layers | [1,310,720 positions](../runs/research/seg-1310720.json). Packed K/V occupies 28,202,447,660 bytes. The highest observed builder footprint was 1,693,223,024 bytes. [The clocks disagree](full_reference.md#dense-extensions-beyond-the-1m-anchor). |
| Independent extension comparison | At 1,179,648 positions the [sealed readback](attention_checks.md#checking-a-sealed-prefix-during-a-long-build) matched all 56 K/V digests for the new rows. The final 512 normalized hidden rows, final logit vector and greedy ID matched the [earlier extension](../runs/overnight/million-extension.json). |
| Three prompts with four predictions each after the entire prefix | [1,048,576 positions](full_reference.md#predictions-after-each-verified-prefix). This is also the planned chain anchor. |
| Reader at 1,310,720 | [2.25 GB peak](../runs/research/probe-1310720-after.time). [Median first prediction](../runs/research/probe-1310720-after.json) took 11.31 s after setup. The whole process took 121.40 s. The three continuations still await independent comparison. |
| Independent reference in progress | At 1,310,720 positions the [first 11 of 28 layers](../runs/research/journal-1310720-layer-11.json) matched both complete K/V digests. They took 3,636.55 s. Peak MLX allocation through layer 11 was 1,476,929,548 bytes. The final process peak is pending. |
| Restart check | The [saved layer 11 inspection](../runs/research/inspect-1310720-layer-11.json) validated the 805,438,464-byte hidden file while the next layer ran. See [pause and resume](full_reference.md#pause-and-resume). |

The checkpoint comparison uses local build records. The extension starts from the earlier million-token build. It does not establish agreement on every hidden row or on the 12 subsequent predictions at 1,179,648. Stock model coverage ends at 131,072 positions. Longer positions are extrapolated.

## Remaining checks and ownership

The active reference recomputes 262,144 rows from the 1,048,576 anchor. Each subsequent link must check appended K/V, final hidden rows and boundary predictions against its own reference. A failed link blocks the 4M claim.

The full 4M reader remains unmeasured. Check staged weights and one KV head at a time against the 5,000,000,000-byte process limit. Report first prediction, total time and logical reads separately. The builder peak above says nothing about reader latency or peak memory.

Keep the packed archive (estimated 90 GB at completion), scratch and 24 GB reserve available. Quadratic compute, independent verification time and disk space remain risks. The attention branch owns the local dense checkpoints, build and verification jobs, reports and this status file. Leave them untouched from the memory worktree and avoid concurrent GPU benchmarks.

Use [the anchored runbook](full_reference.md#run-a-checked-build-with-one-command) in a fresh directory for independent reproduction. The commands in that guide must never share the live builder's output directory. The owner coordinates merges between `goal/full-attn-4m` and `goal/memory`.
