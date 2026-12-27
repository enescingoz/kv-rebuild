# Full attention at 4M · verification status

**Built and verified through 2,097,152 tokens. Work is paused here.** The [4M local run](method.md) is complete. The full-attention run still needs a complete 28-layer comparison at 4M.

| Check | What the saved evidence covers |
|---|---|
| Input | [All 4,194,304 token IDs](../runs/research/inputs-4194304.json) matched the Python source in order. |
| Full 28-layer build | [2,097,152 positions](../runs/research/seg-2097152.json) · 45.12 GB packed KV on disk. The last extension peaked at 2.31 GB and took [19,399.25 s across two runs](full_reference.md#measured-reader-costs). |
| Independent check | [56/56 cumulative K/V digests](../runs/research/audit-2097152.json) matched. We checked [all 28 layers’ hidden rows](full_reference.md#dense-extensions-beyond-the-1m-anchor) for the last 262,144 positions. The [reference](../runs/research/audit-2097152.time) took 23,795.92 s and peaked at 3.60 GB. |
| Prompts after 2M | [12/12 greedy IDs, 66,048 hidden values and 1,823,232 logits](../runs/research/attention-2097152.json) matched across three prompts. [All 12 matched again without the token archive](attention_checks.md#queries-without-the-token-archive). |
| Reader after 2M | [2.48 GB peak](../runs/research/probe-2097152-after.time) · [27.65 s median](../runs/research/probe-2097152-after.json) to the first prediction after setup · 275.86 s total · 45.12 GB of logical KV reads per prediction. |
| [Dynamic KV at 2M](dynamic_kv.md) | Reused the checked 2M prefix. All 12 greedy IDs, logit and hidden digests matched. Staging eight layers reduced peak RAM from 5.025 to 4.22 GB. Generation reached 0.084 tokens/s median. The 70 tokens/s target remains open. |
| [Longer 2M control](dynamic_kv.md#longer-2m-control) | Recorded 32 consecutive predictions from the two-head decoder on the checked prefix. The full run took 348.37 s after setup. |
| Full attention at 4M | [Layer 1 checked](attention_checks.md#what-passed-at-4m). Whole-model predictions and peak reader memory remain unverified. |

## Verified decoding at 2M

[Sampling across the prefix](live_verification.md#sampling-across-the-prefix-at-2m) cut full-history scans from **35 to 31** across the same 16 questions. The reader matched **210/210** predictions, peaked at **4.85 GB** and saved 174.02 GB of logical reads after warmup. First release from a cold start took longer.

[Eight different requests](live_verification.md#eight-different-prompts-with-a-32-token-limit) reached an end token within 32 predictions. All **110/110** IDs and score digests matched at **4.86 GB peak**. The reader took 16.01 s median to first release, scanned 883.06 GB and delivered **0.393 text tokens/s** including prompt processing and cleanup after warmup. Both decoders missed simple questions.

[Reopening a saved sample](live_verification.md#reopening-a-saved-sample-at-2m) saved **43.97 GB of reads** across nine requests. The sample uses 1.16 GB of extra disk. All 107 predictions matched at 4.84 GB peak. Setup fell from 14.91 s to 3.50 s, while the full run rose from 242.50 s to 247.42 s.

[Eight new requests](live_verification.md#eight-new-requests-at-2m) matched **100/100** reference predictions at **4.85 GB peak**. The joint reader with overlapping GPU work took 15 scans versus 23, with 0.473 versus 0.329 text tokens/s including prompt processing and cleanup after warmup. Six requests reached the 16-prediction limit. The reference itself missed simple questions.

[Checking the prompt and draft together](live_verification.md#can-one-scan-finish-a-request) reduced logical reads for four requests from **398.02 GB to 312.63 GB**, including the extra setup scan. The smaller sample peaked at **4.84 GB**. Median completion after setup was **20.70 s**. The cold first release took **30.59 s**, up from 18.82 s. Both variants matched all 26 predictions through the first stop. Interactive speed and answer quality remain open.

[Stopping at the first verified end token](live_verification.md#when-would-a-real-request-finish) took **26.90 s median** after setup across four prompts. All 22 text tokens and four stops matched the reference. None of the answers solved the task.

[Wider GPU tiles](live_verification.md#how-much-time-does-verification-take) preserved all 41 trees and **256/256** scores. The three newer prompts reached **0.434 tokens/s median** at **6.10 GB peak**, up from 0.345. The longest gap between releases was 14.31 s. The separate check with supplied continuations measures verifier cost only.

[Longer continuations](live_verification.md#a-longer-check-on-four-prompts) matched **256/256** greedy IDs, hidden-state and logit digests on four prompts. The anchor overlaps the earlier code check. The three new prompts reached **0.345 verified tokens/s median** at **6.14 GB peak** and stopped at positions 3, 9 and 7. All three answers were unusable. The checked layer-zero table saves 1.62 GB of logical reads per decode round. Each remaining pass still reads 43.51 GB.

[Live retrieval with a smaller sample](live_verification.md) matched all **160/160** predictions, hidden states and logit digests with a **4.88 GB** process peak. On the code prompt, startup plus first prediction took 18.26 s. The other four prompts reached **0.399 tokens/s median**. Every prompt hit an early stop token. The original cache and compact reader remain unchanged.

[Live KV retrieval](dynamic_kv.md#refreshing-historical-rows-while-generating) and full verification matched **160/160** positions. The four additional prompts reached **0.427 tokens/s median** at **6.14 GB** peak. On the 32-position code check the fixed larger sample used three scans, the live sample four. Live updates changed which branches Qwen tried. Interactive speed and answer quality remain open.

The [pipelined reader](dynamic_kv.md#checking-the-archive-during-the-prompt) checked 45.12 GB of packed KV while reading it for the prompt. Setup plus first prediction fell from 55.56 s to **29.28 s** and **34.63 s** in two code trials. Both matched all 32 positions at 4.85 GB peak. This saves a startup pass. Generation still checks the full history on every verification round.

The [tiled reader](dynamic_kv.md#keeping-verification-under-5-gb) matched all **160/160** IDs and BF16 hidden and logit digests across the same five 2M prompts. Peak process footprint stayed at or below **4.81 GB** across the two repeat runs. The code test reached **0.627 tokens/s** after its first token, down from 0.919 in the pilot. Median speed on the other four prompts was **0.472 tokens/s**. A separate 1M code check matched 32/32 at **0.738 tokens/s** and **4.74 GB** peak. Both lengths exceed Qwen’s configured context. Early stop tokens and long pauses still limit usability.

The [segmented verifier](dynamic_kv.md#verifying-one-segment-at-a-time) matched all **160/160** greedy IDs and BF16 hidden and logit digests on the same five prompts. The code test used **4.88 GB**, reached **0.569 tokens/s** and averaged **7.05 GB of KV reads per prediction**. The four other prompts reached **0.414 tokens/s median** at **5.26 GB** peak. All still stopped early. Work continues on verified generation at 2M.

The [priority reader](dynamic_kv.md#checking-longer-paths-per-disk-read) matched all **160** generated IDs, hidden states and logit digests on five 32-token tests. On the code prompt, 8 full scans replaced 17 and reduced logical KV reads to **11.28 GB per prediction**. The pilot and repeat reached 0.497 and 0.329 tokens/s. On the four additional prompts, the median was **0.287 tokens/s** at **6.62 GB** peak. All five emitted early stop tokens. Interactive full-attention generation remains open. The earlier low-memory reader and its 2.48 GB measurement are unchanged.

The [fused resident reader](dynamic_kv.md#decoding-directly-from-packed-kv) matched 512 generated predictions and 208 prompt controls at 65K and 130K. Median speeds with proposals were 23.02 and 15.89 tokens/s. It requires resident KV. The live work targets verified 2M generation. The longer build is paused.

## What would a future 4M run need to pass?

1. Extend the verified 2M prefix rooted in the [independently built 1M prefix](full_reference.md#two-independent-builds-at-1048576-tokens) in 262,144-token steps. Each [link](../runs/research/chain-2097152.json) reuses checked KV and independently recomputes the new positions. The anchor sampled hidden states. Each extension checks every new final row.
2. Compare all 28 layers and run prompts **after** the complete 4,194,304-token prefix. Check greedy IDs and BF16 hidden and logit digests. Qwen’s configured limit is 131,072. Agreement beyond it does not ensure useful answers.
3. Measure a staged, one-head-at-a-time reader below **5 GB peak process memory**. Report setup, first prediction, total time and bytes read. Allow roughly 90 GB of disk KV plus scratch space and a 24 GB reserve.

[Reproduce the verified milestone](full_reference.md#run-a-checked-build-with-one-command) · [Pause and resume](full_reference.md#pause-and-resume) · [Example checkpoint](../runs/research/inspect-1310720-layer-11.json)

The attention work started from `dev` commit `1d8f3d6cc4cc7364dc307d12ead67c99506ed061`. Keep each build in its own directory. Only its runner should write to those checkpoints.
