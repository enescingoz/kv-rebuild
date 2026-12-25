# Full attention at 4,194,304 positions

Starting `dev` commit on `goal/full-attn-4m` is `1d8f3d6cc4cc7364dc307d12ead67c99506ed061`.

## Snapshot at 17:06 UTC on 25 December 2026

| Check | Last completed milestone |
| --- | --- |
| Lossless input recovery | [4,194,304 of 4,194,304 IDs](../runs/research/inputs-4194304.json) matched freshly tokenized Python source in order. The archive uses 2,930,444 bytes. [Input check](full_reference.md#verify-the-4m-input-without-a-model-forward-pass) took 10.50 s. |
| Dense K/V built across 28 layers | [1,310,720 positions](../runs/research/seg-1310720.json). Packed K/V occupies 28,202,447,660 bytes. The highest observed builder footprint was 1,693,223,024 bytes. [The clocks disagree](full_reference.md#dense-extensions-beyond-the-1m-anchor). |
| Independent comparison through 1,310,720 | [28/28 layers and 56/56 K/V digests](../runs/research/audit-1310720.json) matched. All [262,144 new final hidden rows](../runs/research/hidden-1310720.json) matched. The [reference process](../runs/research/audit-1310720.time) took 10,947.30 s and peaked at 2.36 GB. |
| Three prompts after 1,310,720 positions | [12/12 predicted IDs](../runs/research/attention-1310720.json) matched. So did the BF16 digests for 1,823,232 logits and 66,048 hidden values. The short outputs were repetitive. |
| Reader at 1,310,720 | [2.25 GB peak](../runs/research/probe-1310720-after.time). [Median first prediction](../runs/research/probe-1310720-after.json) took 11.31 s after setup. The whole process took 121.40 s. Each prediction scanned 28.20 GB of packed K/V. |
| Active build to 1,572,864 | 1 of 28 layers saved for the segment ending at 1,441,792. Recorded layer time 262.35 s. Highest checkpoint footprint 1,831,241,384 bytes. |
| Restart check | The [saved layer 11 inspection](../runs/research/inspect-1310720-layer-11.json) validated the 805,438,464-byte hidden file while the next layer ran. See [pause and resume](full_reference.md#pause-and-resume). |

The [first reference link](../runs/research/chain-1310720.json) checked the saved K/V at the [1,048,576 anchor](full_reference.md#two-independent-builds-at-1048576-tokens) and recomputed the next 262,144 positions with both heads. The anchor has sampled hidden checks. Stock model coverage ends at 131,072 positions. Longer positions use extrapolated RoPE.

## Remaining checks and ownership

One of twelve planned extensions has passed. Each subsequent link must check K/V, final hidden rows and boundary predictions against its own reference. A failed link blocks the 4M claim.

The full 4M reader remains unmeasured. Check staged weights and one KV head at a time against the 5,000,000,000-byte process limit. Report first prediction, total time and logical reads separately. The builder peak above says nothing about reader latency or peak memory.

Keep the packed archive (estimated 90 GB at completion), scratch and 24 GB reserve available. Quadratic compute, independent verification time and disk space remain risks. The attention branch owns the local dense checkpoints, build and verification jobs, reports and this status file. Leave them untouched from the memory worktree and avoid concurrent GPU benchmarks.

Use [the anchored runbook](full_reference.md#run-a-checked-build-with-one-command) in a fresh directory for independent reproduction. The commands in that guide must never share the live builder's output directory. The owner coordinates merges between `goal/full-attn-4m` and `goal/memory`.
