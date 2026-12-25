# Full attention at 4,194,304 positions

Starting `dev` commit on `goal/full-attn-4m` is `1d8f3d6cc4cc7364dc307d12ead67c99506ed061`.

## Snapshot at 13:08 UTC on 25 December 2026

| Check | Last completed milestone |
| --- | --- |
| Dense K/V built across 28 layers | 1,179,648 positions |
| Independent extension comparison | At 1,179,648 positions the [sealed readback](attention_checks.md#checking-a-sealed-prefix-during-a-long-build) matched all 56 K/V digests for the new rows. The final 512 normalized hidden rows, final logit vector and greedy ID matched the [earlier extension](../runs/overnight/million-extension.json). |
| Three prompts with four predictions each after the entire prefix | [1,048,576 positions](full_reference.md#predictions-after-each-verified-prefix). This is also the planned chain anchor. |
| Active build to 1,310,720 | 7 of 28 layers committed for the next 131,072 positions. The seven recorded layer times total 2,016.3 s including pauses. The builder reported a process peak of 1,693,223,024 bytes through that checkpoint. |

The checkpoint comparison uses local build records. The extension starts from the earlier million-token build. It does not establish agreement on every hidden row or on the 12 subsequent predictions at 1,179,648. Stock model coverage ends at 131,072 positions. Longer positions are extrapolated.

## Remaining checks and ownership

The next independent reference must recompute 262,144 rows from the 1,048,576 anchor. Each subsequent link must check appended K/V, final hidden rows and boundary predictions against its own reference. A failed link blocks the 4M claim.

The full 4M reader remains unmeasured. Check staged weights and one KV head at a time against the 5,000,000,000-byte process limit. Report first prediction, total time and logical reads separately. The builder peak above says nothing about reader latency or peak memory.

Keep the packed archive (estimated 90 GB at completion), scratch and reserve available. Quadratic compute, independent verification time and disk space remain risks. The attention branch owns the local dense checkpoints, build and verification jobs, reports and this status file. Leave them untouched from the memory worktree and avoid concurrent GPU benchmarks.
