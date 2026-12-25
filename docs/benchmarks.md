# KV Rebuild benchmarks

**[Five of seven KV-cache capabilities demonstrated](../README.md#what-have-we-verified)** on an M5 MacBook Air. State comparisons use Qwen2.5-1.5B BF16. The public answer tests use 4-bit Instruct readers. For the KV experiments, the two remaining goals are reliable answers to arbitrary questions and stock-equivalent full attention at 4,194,304 tokens. The separate long-term memory layer (Goal 1) is summarized above.

[Check the numbers](#check-the-numbers) · [Full attention](#full-attention) · [Local replay](#local-replay) · [Finding and answering](#finding-and-answering)

## Reliable long-term memory (Goal 1)

The verifiable memory layer has full public benchmark coverage and reproducible
local evaluations. Strong-reader scores use the user's Codex subscription on
public data only (separate `gpt-6.2-sol` judge confirmation in parentheses).

| Evaluation | Coverage | Result |
|---|---|---|
| LongMemEval-S | full 500 | **85.6%** LLM-judge correct (84.4% separate judge), 14.4% refusal, token F1 0.514 |
| LoCoMo | full 1,986 | **71.8%** LLM-judge correct (71.7% separate judge), 93.3% adversarial refusal, token F1 0.428 |
| MemoryAgentBench | all 3,671 QAs | direct extraction/QA substring EM 0.857; EventQA 0.959; ICL 0.928; Conflict Resolution 0.651 (single-hop 0.982, multi-hop 0.320); RULER-QA 0.760; recsys recall@10 0.179; infbench_sum simplified F1 0.390 |
| Private local history | 28,675 messages / 8.22M tokens | lossless tape 3.04 MB; old-fact answer 0.92 / recall@8 0.96; verify passes |

Details, limitations and dataset hashes: [memory_system.md](memory_system.md) ·
[status-memory.md](status-memory.md). Reproduce the QA runs with
`memory/benchmarks/codex_eval.py`, `memoryagentbench.py` and
`infbench_sum.py`; the core retrieval, integrity and unit tests are local.

## Full attention

**Stock MLX-LM was checked through 131,072 positions.** Two independent builds matched through **1,048,576** extrapolated positions. A two-head reference extended that anchor through **1,310,720**. At 4,194,304 we tested the first layer alone.

| Test | Reference | Result | Records |
|---|---|---|---|
| [Full attention beyond 1M](full_reference.md#dense-extensions-beyond-the-1m-anchor) | 262,144 new positions from the 1M anchor | **1,310,720** positions, 56/56 K/V digests, 262,144/262,144 new final hidden rows and **12/12** predictions matched. Reader peak **2.25 GB** | [Report](../runs/research/attention-1310720.json) · [Chain](../runs/research/chain-1310720.json) |
| [Full attention at 1M](full_reference.md#predictions-after-each-verified-prefix) | Independent two-head build and stock decoder at 524,288, 786,432 and 1,048,576 | **36/36** greedy predictions and **5,469,696** logits matched by digest. All three lengths extrapolate positions | [Run](../runs/research/prefix-audit-1048576.json) · [Peak](../runs/research/prefix-audit-1048576.time) |
| [Attention coverage](page_selection.md#how-much-data-would-an-ideal-page-selector-need) | One continuation at 262,144 tokens | An ideal selector would need at least **30.50%** of the 128-row payload for 99% mass in each query | [Estimate](../runs/research/mass-262144.json) |
| [Skip actual disk pages](page_selection.md#can-we-avoid-reading-those-pages) | 12 separate steps after 262,144 positions | **67.69 → 64.75 GB** logical reads. 1.21 GB extra temporary storage and 12/12 prediction records matched | [Run](../runs/research/selective-262144.json) · [Peak](../runs/research/selective-262144.time) |
| [Selecting KV pages](page_selection.md) | Three prompts after 262,144 tokens | Replaced **5.90%** of page uses with no BF16 differences on 387,072 attention values. The simulation still read every page | [Gap 8](../runs/research/gap8-262144.json) |
| [Sustained drafting](attention_checks.md#can-a-new-prompt-sustain-the-saving) | New prompt after 262,144 tokens | **16/16** greedy predictions and logits matched with 7 reads. Five distinct output IDs, 229 s | [Result](../runs/research/continuation-262144.json) · [Peak](../runs/research/continuation-262144.time) |
| [Guided verification at 262K](attention_checks.md#does-the-saving-survive-at-262144-tokens) | Three separate requests with four predictions each | **12/12** records matched. **45.12 GB** of packed KV reads, down from 67.69 GB. First prediction 17–25 s | [Reads](../runs/research/guided-262144.json) · [Peak](../runs/research/guided-262144.time) |
| [Draft from the prompt](attention_checks.md#can-the-prompt-choose-a-better-draft) | 2,048-token control, three separate requests | **12/12** predictions and scores matched in six archive scans. Accepted all six proposals | [Reads](../runs/research/guided-smoke.json) · [Memory](../runs/research/guided-smoke.time) |
| [Draft from an earlier reply](attention_checks.md#can-a-previous-reply-save-a-scan) | Two new prompts after 917,504 tokens | **8/8** matched a direct decode with the same archive. Four scans, 355 s vs 239 s directly | [Trial](../runs/research/tree-917504.json) · [Peak](../runs/research/tree-917504.time) |
| [Three prompts sharing one prefix](attention_checks.md#can-three-independent-prompts-share-four-reads) | Three four-token replies at 262,144 tokens | **67.69 → 22.56 GB** read. **12/12** matched the full-width reference in both prompt orders | [Batch](../runs/research/joined-262144.json) · [Peak](../runs/research/joined-262144.time) |
| [First prediction with integrity checks](attention_checks.md#can-we-verify-the-archive-and-answer-in-one-pass) | Paired startup at 262,144 tokens | Packed reads **16.92 → 5.64 GB**, mean time **15.97 → 12.92 s** for one prompt | [Trial](../runs/research/first-262144.json) · [Peak](../runs/research/first-262144.time) |
| [Fewer attention calls at 1M](attention_checks.md#can-fewer-calls-speed-up-the-million-token-build) | Last 2,560 rows of the first layer | 512 and 640 widths agreed on **3,932,160** outputs. The 640-row version was slower | [Trial](../runs/research/retile-1048576.json) · [Peak](../runs/research/retile-1048576.time) |
| [Attention head timing](attention_checks.md#does-running-both-kv-heads-together-help) | Synthetic 512-row tile at 1,048,576 | 0/786,432 differences. Split **1.292 s**, combined **1.311 s** | [Trial](../runs/research/width-1048576.json) |
| [1M KV build](full_reference.md#two-independent-builds-at-1048576-tokens) | 30.06 GB uncompressed BF16 KV on disk | **56/56** K and V fingerprints, **8/8** block ends. 22.56 GB packed on disk, **1.70 GB** highest recorded process footprint | [Build](../runs/research/seg-1048576.json) · [Peak](../runs/research/seg-1048576-peak.time) |
| [Query cost at 1M](full_reference.md#what-does-a-query-cost-at-1m) | Three separate queries with the archive open | Median **26.39 s** to first prediction, **2.00 GB** peak, **22.56 GB** packed KV on disk | [Run](../runs/research/probe-1048576-after.json) · [Peak](../runs/research/probe-1048576-after.time) |
| [1M input verification](full_reference.md#checking-the-million-token-reference-before-reuse) | Pinned staged control and original Python source | **1,048,576** token IDs matched. No 1M decoder predictions checked here | [Inputs](../runs/research/million-input.json) |
| [Chained verification](attention_checks.md#can-a-chain-of-checks-reproduce-a-fresh-run) | Fresh full-width replay and stock Qwen at 3,072 | **12/12** predictions and **1,823,232** logits matched stock | [Chain](../runs/research/chain-verify.json) |
| [CPU readback](attention_checks.md#what-survives-a-full-disk-read) | Seven cumulative checkpoints through 917,504 | **392/392** KV digests matched the builder. Storage check only | [Readback](../runs/research/readback-917504.json) |
| [Known attention outputs at 4M](attention_checks.md) | Two synthetic BF16 paths, 16 cases | 0 differences in **1,694,208** values per path. The mask-off control changed 24 | [Result](../runs/research/mix-4194304.json) · [4.43 GB peak](../runs/research/mix-4194304.time) |
| [Final hidden rows](attention_checks.md#which-hidden-rows-matched) | 2,048-token budgeted build, older 262,144 audit | All 2,048 raw final rows matched in the small run. 257 normalized blocks matched in the larger run | [Small](../runs/research/final-rows-small.json) · [Larger](../runs/research/final-rows-262144.json) |
| [Native cache](dense_archive.md) | Stock Qwen, 131,072 tokens | 🟢 **28/28** KV layers and **256/256** prefill blocks matched | [Stock](../runs/overnight/native-reference.json) · [Staged](../runs/overnight/staged-native.json) |
| [Prediction quality](position_quality.md) | 77.17% next-token accuracy on three Python blocks read alone | Same blocks **8.74%** after 262,144 prior tokens and **4.50%** after 786,432. Six original block checks still matched | [Scores](../runs/research/quality-786432.json) · [Peak](../runs/research/quality-786432.time) |
| [Rare identifier recall](passage_use.md) | Eight exact cues after 262,144 tokens | **0/8** greedy hits with either reader, **8/8** with exact archive search | [Paired source checks](passage_use.md#how-we-tested-direct-use-of-a-passage) |
| [Copy from the 4M archive](passage_use.md#if-we-already-have-an-exact-quote) | 1,024 sampled positions, 32-token cues | **1,010** agreed next tokens, **804** complete 32-token continuations. No model | [Counts](../runs/research/quote-trial.json) · [Peak](../runs/research/quote-trial.time) |
| [Swap the correct value](rotary_distance.md#does-the-answer-follow-a-changed-fact) | 4,096 visible tokens and a synthetic gap | Both assignments correct for **0/30** distant, **16/30** with the slow-pair change, **28/30** adjacent | [One](../runs/research/swapped-60241.json) · [Two](../runs/research/swapped-60242.json) · [Three](../runs/research/swapped-60243.json) |
| [Adjusting distant keys](rotary_distance.md) | Three fixed blocks after 262,144 tokens | **8.74% → 65.56%** next-token accuracy. Recent keys alone gave **44.88%**. This changes predictions | [Block A](../runs/research/slow-1048576.json) · [B](../runs/research/slow-2097152.json) · [C](../runs/research/slow-3145728.json) |
| [Position versus history](position_quality.md#does-the-position-number-alone-change-the-prediction) | 32 blocks, 16,352 targets | Alone at zero **66.56%**, alone at 4M offset **66.33%**. With actual history beyond 131K, second-half accuracy fell from **68.46% to 28.91%** | [Scores](../runs/research/offset-control.json) · [Peak](../runs/research/offset-control.time) |
| [All 262,143 adjacent targets](position_quality.md#every-adjacent-pair-through-262144) | Full-width decoder, CPU output projection | First half **76.56%**, second half **31.69%**. Last 32K **10.63%**. This is a quality check | [Scores](../runs/research/cpu-reference-262144.json) · [Peak](../runs/research/cpu-reference-262144.time) |
| [Packed build at 786,432](scaling.md#extending-to-786432) | Six checkpoints in a separate million-token build | **6/6** final blocks matched. **16.92 GB** on disk | [Build](../runs/research/seg-786432.json) |
| [Readers at 524,288](scaling.md) | Shared 11.28 GB of packed KV, three prompts | **12/12** predictions matched across readers. Best median to first prediction **3.30 s** | [Build](../runs/research/seg-524288.json) · [Read ahead](../runs/research/prefetch-524288.json) |
| [Independent extrapolated reference](extended_cache.md#independent-check) | Recompute all 262,144 input rows using stock Qwen decoder blocks | **28/28** KV layers, **12/12** predictions and **1,823,232** logits matched by digest | [Full width](../runs/research/audit-262144.json) · [Mapped](../runs/research/mapped-262144.json) |
| [Packed cache at 262,144](extended_cache.md) | 7.52 GB raw, extrapolated beyond the configured window | **5.64 GB** on disk. Staged queries peaked at **1.39 GB**. The draft accepted 0/9 proposed tokens | [Build](../runs/research/seg-262144.json) · [Queries](../runs/research/probe-262144-after.json) |
| [Prompts after the full input](full_reference.md) | Stock MLX-LM after 2,048 tokens | Three readers reproduced the same 12 predictions, hidden and vocabulary fingerprints | [Stock](../runs/research/stock-2560.json) · [Audit](../runs/research/audit-2048.json) |
| [Prompt width regression](full_reference.md#can-correct-token-choices-hide-numerical-errors) | All 26 chosen IDs agreed, 20/26 score vectors matched | **26/26** complete score vectors after fixing six- to eight-token prompts. 2,048-token prefix | [Scores](../runs/research/attention-widths.json) · [Peak](../runs/research/attention-widths.time) |
| [Two lengths in one verification pass](full_reference.md#check-several-prefix-lengths-in-one-pass) | Full-width reference through 262,144 | **24/24** predictions after 131,072 and 262,144. One 5.64 GB data pass to check supplied continuations | [Verifier](../runs/research/prefix-audit-262144.json) · [Peak](../runs/research/prefix-audit-262144.time) |
| [Grow a packed cache](segmented_dense.md) | Stock MLX-LM at 131,072 tokens | **2.82 GB** on disk, **1.27 GB** build peak and **0.90 GB** batch peak. All 60 predictions matched | [Build](../runs/research/seg-131072.json) · [Batch](../runs/research/seg-131072-query.json) |
| [Direct reads into MLX](packed_attention.md) | Copying, 28.36 s for 15 individual prompts | **17.86 s** with resident weights, 60/60 predictions matched stock | [Copy](../runs/research/copy-single.json) · [Direct](../runs/research/direct-single.json) |
| [Pack full BF16 KV](packed_attention.md#what-did-lossless-compression-save) | 3.76 GB raw, 131,072 tokens | **2.82 GB** on disk, 28/28 layers matched after decoding | [Storage](../runs/research/packed-control.json) |
| [New prompts](dense_archive.md#how-we-checked-it) | 3 prompts at each of 5 positions, 4 predictions each | 🟢 **60/60** greedy IDs and **9,116,160/9,116,160** logits matched | [Batch](../runs/overnight/native-heads.json) · [Individual](../runs/overnight/native-single.json) |
| [Reopen at eight lengths](staged_attention.md#what-was-verified) | Saved dense run through 1,048,576 | 🟡 **8/8** final blocks matched using the same historical KV | [Build](../runs/overnight/million-build.json) · [Reopen](../runs/overnight/million-fork.json) |
| [Append 131,072 tokens](staged_attention.md#can-we-extend-the-archive) | Original 1,048,576-token cache | 🟡 **28/28** layers matched over 8,192 overlapping positions. The new final block matched after reopening | [Append](../runs/overnight/million-extension.json) · [Small control](../runs/overnight/extension-control.json) |
| [First layer at 4M](first_layer.md) | Project every token | 🟡 Project each distinct ID once. K, V and **786,432/786,432** final-block hidden values matched | [Full projection](../runs/overnight/aligned-full.json) · [Gather](../runs/overnight/aligned-gather.json) |
| [Two heads at 4M](first_layer.md#can-both-heads-fit-at-4m) | Layer 1 of 28, both heads together | **4.76 GB** process peak. Last 512 rows and six new steps matched. [All layers at 2,048](full_reference.md#stream-hidden-rows-through-disk) | [Two heads](../runs/research/stream-boundary.json) · [Peak](../runs/research/stream-boundary.time) |
| [New prompts after 4M](first_layer.md#can-we-query-after-the-last-archived-token) | Three prompts, each followed by a fixed newline | First layer only. **56,832/56,832** hidden values matched by digest. Direct reader **4.48 GB** peak. Reading keys ahead exceeded 5 GB | [Control](../runs/research/boundary-reference.json) · [Direct](../runs/research/boundary-direct.json) · [Read ahead](../runs/research/boundary-keys.json) |
| [Reuse a value vector by token ID](dense_archive.md#can-one-value-vector-represent-each-token-id) | 123,388 repeated IDs at native length | 🔴 All matched in layer 1. **Zero** matched the first occurrence in each later layer | [Layer counts](../runs/overnight/shared-values.json) |

### Stock Qwen vs KV Rebuild

Both runs used full attention at Qwen’s configured limit. KV Rebuild stored the [packed cache](segmented_dense.md#reproduce) on disk.

| Measurement | [Stock Qwen](../runs/overnight/native-reference.json) | KV Rebuild |
|---|---:|---:|
| Input tokens | 131,072 | 131,072 |
| Peak process memory, reference / staged build | 🔴 [7.63 GB](../runs/overnight/native-reference.time) | 🟢 [1.27 GB](../runs/research/seg-131072.time) |
| Peak process memory, separate query batch | — | 🟢 [0.90 GB](../runs/research/seg-131072-query.time) |
| Dense KV stored on disk | 0 GB | [2.82 GB](../runs/research/seg-131072.json) |
| Layers with matching keys and values | Reference | **28/28** |
| Greedy predictions matched | Reference | [**60/60**](../runs/research/seg-131072-query.json) |
| BF16 logits matched by digest | Reference | **9,116,160/9,116,160** |
| Retraining required | No | No |

### What fits in memory?

| Measurement | Native build | Extended build | Append to extended build |
|---|---:|---:|---:|
| History after this step | 131,072 | 1,048,576 | 1,179,648 |
| Peak process footprint | [1.27 GB](../runs/overnight/staged-native.time) | [4.94 GB](../runs/overnight/million-build.time) | [3.44 GB](../runs/overnight/million-extension.time) |
| Dense KV files after this step | 3.76 GB | 30.06 GB | 33.82 GB |
| Command wall time including checks | 5.1 min | 4 h 35 min | 78.0 min |

The last column covers only the append process. Each step needs its own working memory. KV file sizes exclude weights, restart checkpoints and scratch files. See the [stock vs KV Rebuild table](#stock-qwen-vs-kv-rebuild) and [storage accounting](staged_attention.md#what-occupies-memory).

### Which reader helps?

Each row uses the **same six requests** on the 1,048,576-token archive. Three start at 130,560 tokens and three at 1,048,064. All four predictions per request matched the buffered run. For the longer prefixes this is a consistency test against the same archive.

| Reader | Peak process | Six requests, total | KV bytes requested |
|---|---:|---:|---:|
| [Buffered, individual](../runs/overnight/million-fork.json) | 🔴 [5.58 GB](../runs/overnight/million-fork.time) | 168.51 s | 405.52 GB |
| [Memory mapped](../runs/overnight/million-mapped.json) | [3.19 GB](../runs/overnight/million-mapped.time) | 578.46 s | 405.52 GB |
| [Short-window draft](../runs/overnight/million-draft.json) | 🔴 [5.33 GB](../runs/overnight/million-draft.time) | 193.61 s | 386.81 GB |
| [Shared batch](../runs/overnight/million-batch.json) | [4.89 GB](../runs/overnight/million-batch.time) | 80.97 s | 120.20 GB |
| [One KV head, individual](../runs/overnight/million-single.json) | [2.14 GB](../runs/overnight/million-single.time) | 112.83 s | 405.52 GB |
| [One KV head, shared batch](../runs/overnight/million-heads.json) | 🟢 [2.07 GB](../runs/overnight/million-heads.time) | **72.06 s** | **120.20 GB** |

The batch improves total time. For one request near 1M, the individual split reader delivered the first prediction in **11.71 s** and four in **33.98 s** at the median. The batch produced its first predictions after **29.91 s**. [Reproduce the runs](staged_attention.md#reproduce).

## Local replay

Here the reference is an uninterrupted **local-attention** stream. The model retains four opening positions and a rolling tail between blocks. The token archive lets it rebuild evicted states.

| Test | Control | KV Rebuild | Records |
|---|---|---|---|
| [4M Python archive](method.md#storage-and-validation) | Original token IDs | **4,194,304/4,194,304** recovered. 2.93 MB archive plus 2.64 MB active KV | [ID checks](../runs/continuous.json) · [Peak](../runs/continuous.time) |
| [Model state at 71 blocks](method.md#full-run-on-python-source) | Short replay matched 0/71 | **71/71** matched bit for bit | [State checks](../runs/continuous.json) |
| [Predict at six known offsets](direct_seek.md) | Last block alone matched 114/192 tokens | **192/192** tokens and **29,171,712/29,171,712** logits matched | [Continuous](../runs/dev/continuous-full.json) · [Cold start](../runs/dev/direct.json) |
| [Rebuild six nearby blocks](seek_many.md#standalone-timings) | 5.739 s independently | **1.592 s** together. No improvement on scattered positions | [Standalone](../runs/dev/seek-many.json) · [Shared GPU](../runs/dev/seek-many-contended.json) |
| [Reorder work by layer](wavefront.md) | 904 ms per seek | 919 ms. No standalone speedup | [Layer order](../runs/dev/wavefront.json) · [Async control](../runs/dev/async-submit.json) |
| [Check against stock attention](dense_archive.md#does-exact-local-replay-reproduce-full-attention) | Stock chose 198/255 actual next tokens | 🔴 Local chose 166/255. **0/316** complete score vectors matched stock | [131K](../runs/overnight/attention-gap.json) · [Separate 8K test](dense.md) |

## Finding and answering

These tests separate locating evidence, restoring a state and producing a correct answer. Each row uses its own fixture and scoring rule.

| Test | Baseline | Result | Records |
|---|---|---|---|
| [Five planted codes](kv-only.md) | Remove the five retained spans, 0/5 | Original prompts 5/5. Reworded prompts 3/5 | [Stream](../runs/kv_only/stream.json) · [Control](../runs/kv_only/replay.json) |
| [Look up an ID](indexed_lookup.md) | Scan 317.60 ms on 16 paired searches | Index **5.59 ms** on the same 16. Rereading answered **1,024/1,024** | [Index](../runs/dev/indexed.json) · [Answers](../runs/dev/answers.json) |
| [Reread or replay](replay.md) | Reread 25 tokens in 0.552 s | Rebuild KV in 1.831 s. Both answered 32/32 | [Paired timings](../runs/comparisons/lookups.json) |
| [Synthetic facts in Python](history.md) | Focused reader 35/48 | Event reader 45/48 with all evidence | [Comments](../runs/dev/comments.json) · [Events](../runs/dev/events-test.json) |
| [Changed facts](event_memory.md#would-it-notice-a-change-in-the-source) | Rotate assignments and swap cities | Timeline 32/32, two-hop 32/32, reworded roles 28/32 across both versions | [Paired edits](../runs/dev/changed-events.json) |
| [Paraphrase search](role_search.md#a-second-blind-test) | One-way ranking 56/64 | Two-way ranking **61/64** | [Second test](../runs/dev/alias-replication.json) |
| [Search and restore a state](semantic_rewind.md) | Supplying the right location gave 64/64 | Blind search plus rewind **61/64**. All 976 predictions at correct hits matched | [Reference](../runs/overnight/semantic-reference.json) · [Replay](../runs/overnight/semantic-stream.json) |
| [Generate a name](semantic_rewind.md#does-it-help-answer-questions) | Reread visible IDs, 120/128 | Full restored local KV, **121/128**. Rereading was faster | [Six controls](../runs/overnight/semantic-controls.json) |
| [Search without model weights](contrast_memory.md#what-did-the-word-index-recover) | 13 verified archives, one authorized history at a time | **439/470** complete session sets in ten conversations. **367/470** complete evidence sets in ten excerpts from the top five | [Search](../runs/research/lexical-archive.json) · [Peak](../runs/research/lexical-archive.time) |
| [CPU search by speaker and turn](contrast_memory.md) | Whole-session BM25 found 134/288 complete evidence sets in five hits across mixed histories | CPU **167/288**, neural reranking 173/288. Within a single history, combining both in ten slots lost 10 successes overall | [CPU](../runs/research/contrast-cpu.json) · [Combination](../runs/research/coverage.json) |
| [Public session retrieval](public_qa.md#search) | [Earlier top ten](conversation_search.md) 455/470 within history, 322/470 mixed | Reranked **461/470** within history, **345/470** mixed | [Search](../runs/overnight/public-qa.json) |
| [Live conversation branches](public_qa.md#live-search-rewind-and-inference) | Saved choices for 39 single-session questions | **39/39** branches reproduced. **38/39** contained the required evidence | [Live](../runs/overnight/live-query.json) · [Repeat](../runs/overnight/live-api.json) |
| [Answer from public evidence](public_qa.md#reading-the-top-five-within-the-right-history) | Top session, 101/470 exact | Top five **110/470**. Handing the reader only labeled sessions gave 131/470 | [Top five](../runs/overnight/focused-qa.json) · [Controls](../runs/overnight/evidence-scope.json) |
| [Stronger reader, same five sessions](reader_trial.md) | Qwen2.5-1.5B, 110/470 exact | Qwen3-4B, **141/470** exact. Correct refusals rose from 2/30 to 14/30. False refusals rose from 2 to 35 | [Reader](../runs/research/reader-4b.json) · [Peak](../runs/research/reader-4b.time) |
| [First and last reports](reported_updates.md) | 36 fresh synthetic stories, 26 checks each | Choosing by date recovered **270/576** quotes with the right source. Only **1/36** passed all controls and wording changes | [Scores](../runs/research/report-blind.json) |
| [Check Qwen quotes](reported_updates.md#does-a-second-model-reject-a-quote-about-the-wrong-subject) | 300/576 correct in 36 development stories | **320/576** after filtering. More wrong versions, fewer wrong subjects. **4/36** passed all checks | [Quotes](../runs/research/quoted-gpu-second.json) · [Verifier](../runs/research/filter-second.json) |
| [Answers with message citations](cited_reader.md) | Short answer 141/470, 14/30 correct refusals | **144/470** exact, **86/470** exact with all marked source sessions covered. Correct refusals fell to **1/30** | [Reader](../runs/research/citation-4b.json) · [Sources](../runs/research/citation-4b-audit.json) |
| [Retry malformed citations](cited_reader.md#retry-a-malformed-reply) | 59 malformed replies | 21 still malformed. **148/470** exact, **90/470** exact with marked evidence. Gave eight more unsupported answers on missing facts | [Retry](../runs/research/retry-4b.json) · [Audit](../runs/research/retry-4b-audit.json) |
| [Worked examples on the same citations](cited_reader.md#results-with-examples) | 148/470 exact and 5/30 correct refusals | **151/470** exact and **11/30** correct refusals. Exact with marked sources fell to 87/470 | [Paired run](../runs/research/notes-examples.json) |
| [Remove a necessary message](cited_reader.md#what-happens-when-one-fact-disappears) | 12 synthetic pairs | Worked examples passed **0/12** pairs. The arithmetic rule passed only **3/16** fresh math pairs | [Paired results](../runs/research/notes-twins.json) · [Fresh math](../runs/research/claim-unseen.json) |
| [Reading the citations again](cited_reader.md#can-a-second-read-help-with-many-citations) | 119 replies with over five sources | 114 direct and 118 note-taking replies were malformed. Both approaches lost **16** exact answers | [Paired run](../runs/research/notes-trial.json) |
| [Expand after a malformed reply](cited_reader.md#can-a-malformed-answer-trigger-a-wider-read) | Saved outcomes on 500 development questions | **161/470** exact. Checking for a refusal first gave **156/470** and **16/30** correct refusals | [Offline replay](../runs/research/compact-qa.json) |
| [Five excerpts total](cited_reader.md#what-if-the-reader-sees-only-five-excerpts) | Same reader on 500 questions | **144 → 154** exact answers. With marked sources **86 → 93**. Median 5.34 → 1.91 s | [Run](../runs/research/short5-4b.json) · [Peak](../runs/research/short5-4b.time) |
| [Choosing evidence from messages](cited_reader.md#which-messages-contain-the-evidence) | Model citations covered marked turns in **228/470** | Simple word overlap **248/470** at the same count per question. This tests evidence selection alone | [Selection](../runs/research/message-selection.json) · [Peak](../runs/research/message-selection.time) |
| [Optional MiniLM message selection](cited_reader.md#does-a-separate-model-help-select-messages) | Five excerpts by word overlap covered 336/470 | MiniLM covered **369/470** with five excerpts, **395/470** with ten. Both methods used the same neural session search | [Selection](../runs/research/message-neural.json) · [Peak](../runs/research/message-neural.time) |
| [When evidence goes missing](paired_evidence.md) | 64 PFaithBench pairs | **17 → 21** complete answer and refusal pairs. One correct answer lost | [Run](../runs/research/pfaith-gpu.json) · [Peak](../runs/research/pfaith-gpu.time) |
| [Same-model refusal check](cited_reader.md#can-the-same-reader-catch-missing-facts) | 18 guesses across 30 missing facts | **14** guesses, 148/470 exact answers preserved. Checking first increased false refusals from 28 to 46 | [Paired replay](../runs/research/refusal-gate.json) |
| [One shared 4M timeline](timeline.md) | 64 synthetic stories, five time and wording checks each | **43/64** current answers with both sources. **23/64** paraphrases and **128/128** correct refusals | [Run](../runs/research/timeline-4m.json) · [Peak](../runs/research/timeline-4m.time) |
| [Two facts after an update](bridge_memory.md) | 24 synthetic families with nine checks each | **84/120** correct answers with both sources and **93/96** correct refusals. 14 families passed everything | [Trial](../runs/research/bridge-blind.json) · [Peak](../runs/research/bridge-blind.time) |
| [Extractive reader](extractive_memory.md) | 500 time-limited histories, CPU | Stricter margin gave **71/429** eligible exact answers and **25/30** correct refusals | [Results](../runs/research/span-trial.json) · [0.51 GB](../runs/research/span-trial.time) |
| [Wider evidence search](time_memory.md#can-we-fit-more-evidence-in-the-same-space) | Same per-question character limit | **360 → 372 of 429** inputs covered marked turns from every required session. Answer quality pending | [Trial](../runs/research/broad-test.json) |
| [Arithmetic from events](operand_memory.md) | 163 LongMemEval-S questions | BGE selection plus arithmetic produced **10/55** supported durations and **1/89** supported counts. All **11/11** missing questions refused | [Real](../runs/research/operand-real.json) · [Synthetic](../runs/research/operand-fresh.json) |
| [Cited calendar and count operations](operand_memory.md#which-operations-worked) | 163 time-filtered questions | Correct quantity with marked sources on **15/55** eligible durations and **0/89** eligible counts | [Run](../runs/research/quantity-real.json) · [Peak](../runs/research/quantity-real-peak.time) |
| [Dated counts](amount_memory.md) | 32 fresh synthetic cases | **12/21** correct quantities and **10/11** correct refusals. No answers on 98 real benchmark questions | [Trial](../runs/research/amount-revised.json) |
| [Numbers in the evidence](amount_memory.md#is-the-right-number-in-the-retrieved-evidence) | LongMemEval-S count subset | Numbers plus topic excerpts retained **59/90** complete marked sets, down from 70 | [Audit](../runs/research/number-audit.json) |
| [Time-aware answers](time_memory.md) | Two synthetic facts at three cutoffs in 4M | 2/2 refusals, 4/4 correct cited answers. Separate date swap passed 8/8 | [Live](../runs/research/time-stream.json) · [Swap](../runs/research/time-swap.json) |
| [Strict time cutoff](time_memory.md#what-changed-on-real-benchmark-histories) | 500 histories, CPU ranker | 161 → 0 future hits in top five. 41 questions required later records | [Time audit](../runs/research/time-paired.json) |
| [Earlier calendar with verified user turns](duration_trial.md#calendar-with-verified-user-turns) | No model weights, one eligible history | **13/14** correct with marked evidence, **51/65** deferred. All 21 quotes reopened | [Results](../runs/research/turn-calendar.json) · [Peak](../runs/research/turn-calendar.time) |
| [Elapsed time on retrieved facts](duration_trial.md) | 10/62 correct durations | **24/62** with a calendar tool. On 38 set aside, **7 → 14**. Exact text on the full dataset rose by one | [Exact text](../runs/research/elapsed-trial.json) · [Durations](../runs/research/duration-trial.json) |
| [Refuse unsupported answers](public_qa.md#can-we-avoid-unsupported-answers) | 2/30 correct refusals | Verifier 29/30, but only 35/470 exact answers retained | [Refusal tradeoff](../runs/overnight/answer-support.json) |

LongMemEval-S answer scores use normalized text matching. They can penalize valid paraphrases. They are separate from the benchmark’s official judging protocol.

<details>
<summary>Additional controls and development runs</summary>

These are whole-command measurements. Wall time includes startup and verification. Development examples helped tune the ranking rule and are excluded from blind-test scores.

| Control | Observation | Peak process | Wall time |
|---|---|---:|---:|
| [Event reader development set](../runs/dev/events-dev.json) | 46/48 answers with evidence | [0.41 GB](../runs/dev/events-dev.time) | 52.22 s |
| [Ranking calibration](../runs/dev/alias-development.json) | 416/416 with evidence on four previously used fixtures | [2.30 GB](../runs/dev/alias-development.time) | 327.50 s |
| [Local vs stock at 131K](../runs/overnight/attention-gap.json) | 55/256 next-token choices differed at block ends | [3.39 GB](../runs/overnight/attention-gap.time) | 83.34 s |
| [Native queries without batching](../runs/overnight/native-serial.json) | 15 prompts, 60/60 predictions matched stock | [1.73 GB](../runs/overnight/native-serial.time) | 59.13 s |
| [Short append](../runs/overnight/extension-control.json) | 4,096 positions added. All 28 layers matched over the overlap | [1.32 GB](../runs/overnight/extension-control.time) | 31.71 s |
| [Wide projection with 8,192-row tiles](../runs/overnight/layer-full.json) | Failed the stock KV checksum | [5.31 GB](../runs/overnight/layer-full.time) | 18.08 s |
| [Dictionary with 8,192-row tiles](../runs/overnight/layer-dictionary.json) | Matched the wide run and failed the stock KV checksum | [4.44 GB](../runs/overnight/layer-dictionary.time) | 16.50 s |
| [Evidence selection](../runs/overnight/evidence-scope.json) | 101/470 exact from the top session, 131/470 using labeled sessions | [2.48 GB](../runs/overnight/evidence-scope.time) | 364.19 s |
| [Answer verification](../runs/overnight/answer-support.json) | 29/30 correct refusals with the positive-score rule | [3.38 GB](../runs/overnight/answer-support.time) | 825.74 s |

</details>

## Check the numbers

**Quick audit.** From the repository root, use Python 3.10 or later. No model download, MLX installation or GPU is required.

```bash
python3 experiments/test_benchmark_tables.py -v
python3 experiments/test_research_results.py -v
```

The [audit](../experiments/test_benchmark_tables.py) compares saved IDs and tensor fingerprints, reads the macOS memory logs and checks the headline numbers against the Markdown tables. It can catch inconsistent reports. Independent reproduction requires fresh model runs.

**Repeat the experiments.** Use the [pinned environment](method.md#reproduce). The links in each table lead to the corresponding methods, limitations and commands. Start with [native full attention](dense_archive.md#reproduce), [local replay](method.md#continuous-audit-and-restart) or [conversation memory](public_qa.md#reproduce).

- **Memory** uses decimal GB and MB. A process peak is the `peak memory footprint` line from macOS `/usr/bin/time -l`. Disk bytes and system file caches are separate.
- **Time** depends on other workloads and disk caching. Query timings exclude model loading and archive validation unless specified. Logical reads can be served from RAM.
- **Exact** applies to the named reference and sampled positions. Saved reports include counts and SHA-256 fingerprints. Model weights, source corpora, private archives and dense KV files stay out of Git.
