# KV Rebuild

Run long-context models on Apple Silicon with less RAM. KV Rebuild saves model state to disk and loads it as the model answers. **Open source. Reproducible. No retraining required.**

[Qwen4 chat](#qwen4-35b-a3b) · [Qwen2.5 experiments](#qwen25-15b) · [Benchmarks and proof](#what-have-we-verified)

## Qwen4-35B-A3B

> We ran Qwen4 with a **prepared 524,288-token history** on a 32 GB M5 MacBook Air. Long replies ran at **10.04–11.38 tokens/s** with **7.14 GB peak process memory**. All **771 predictions** across three chats matched Qwen4’s full-cache reference bit for bit.

| Tokens · attention | Weights + cache in RAM (est.) | KV Rebuild peak RAM | Context storage |
|---|---:|---:|---|
| [524,288 · Native sparse](docs/qwen4-chat.md#three-chats-at-512k) | 🔴 [**34.02 GB**](docs/qwen4-readers.md#memory-at-512k) | 🟢 [**7.14 GB**](runs/qwen4/524288/chat/joint) | [**12.48 GB**](runs/qwen4/524288/chat/audit.json) on disk |

- **Live chat** · Start empty. Type a question, use `/paste` or load a file with `/file`. Each completed turn saves automatically, so you can resume without reprocessing the conversation.
- **[Rewind a recorded reply](docs/qwen4-rewind.md#try-a-fork)** · Pick a token and try a different continuation. The recording tool keeps the original reply intact.
- ⬇️ **RAM at 512K** · **34.02 GB** estimated for resident weights and cache → **7.14 GB** measured peak for the chat process.
- ⬆️ **Upfront cost** · Qwen4 still has to process new text. Preparing a reusable history took **about 1 hour for 300K** and **83 minutes for 512K**. The 300K history reopened in **2.62 seconds** (median).
- **300K document recall** · Qwen4 answered **46/50 questions correctly (92%)** at **6.70 GB peak process memory**. We reopened the same private document in a fresh chat for each question.
- **How it works** · As Qwen4 generates a reply, it selects past KV blocks and model experts. KV Rebuild loads them from disk on demand.
- **Memory** · The estimate counts the oQ4e text weights, prediction head and native cache. Both setups leave the 12.80 GB lookup table on disk. Process peaks exclude the OS file cache.
- **Try it** · [Start or resume a chat](docs/qwen4-live.md) · [Prepare a document](docs/qwen4-chat.md#chat-with-a-local-text-file) · [Open a saved history](docs/qwen4-chat.md) · [Repeat the 512K test](docs/qwen4.md#repeat-on-apple-silicon)

## Qwen2.5-1.5B

> We streamed **4,194,304 tokens** of Python through **Qwen2.5-1.5B on an M5 MacBook Air** at **3.44 GB peak RAM**. With local attention, the active cache and archive together used **5.57 MB**. We recovered **every input token** and rebuilt past local KV states on demand.
>
> With **full attention at 2,097,152 tokens**, our reader matched **all 12 reference predictions bit for bit**. Keeping the weights and full cache in RAM would take an estimated **63.22 GB**. We kept **45.12 GB of KV on disk** and loaded one layer at a time. Inference peaked at **2.48 GB of RAM** without rerunning the history for each query.

> [!NOTE]
> - **Full attention (up to 2M)** · Run inference over the entire history with much less RAM by loading the KV cache from disk one layer at a time.
> - **[Compact reader (2M)](docs/compact_reader.md)** · Save every token ID to disk and reopen the archive later. For each question, the reader selects passages before Qwen starts answering.
> - **Local attention (4M)** · Use the archive as searchable long-term memory and rebuild past local KV states on demand.

| Tokens · attention | Full attention in RAM (est.) | KV Rebuild peak RAM | Context storage |
|---|---:|---:|---|
| [1,310,720 · Full](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) | 🔴 **40.67 GB** | 🟢 [**2.25 GB**](runs/research/probe-1310720-after.time) | **28.20 GB** KV on disk |
| [1,572,864 · Full](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) | 🔴 **48.18 GB** | 🟢 [**2.35 GB**](runs/research/probe-1572864-after.time) | **33.84 GB** KV on disk |
| [1,835,008 · Full](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) | 🔴 **55.70 GB** | 🟢 [**2.55 GB**](runs/research/probe-1835008-after.time) | **39.48 GB** KV on disk |
| [2,097,152 · Full](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) | 🔴 **63.22 GB** | 🟢 [**2.48 GB**](runs/research/probe-2097152-after.time) | **45.12 GB** KV on disk |
| [4,194,304 · Local](docs/method.md#memory-at-4m-tokens) | 🔴 **123.35 GB** | 🟢 [**3.44 GB**](runs/continuous.time) | **5.57 MB** archive + active KV |

- **4M local attention** · **2.93 MB** for the token archive + **2.64 MB** for 92 active positions. A [full BF16 KV cache](docs/method.md#memory-at-4m-tokens) alone would take **120.26 GB**.
- **RAM** · Estimates include weights and full KV. Measured peaks cover full-attention inference or the local stream, including runtime overhead and excluding the system file cache.

## What have we verified?

### Qwen4-35B-A3B

| Feature | Evidence | Status | Proof |
|---|---|---|---|
| **512K chat** | • **3 chats · 14 turns** over one saved railway log<br>• **1.42–1.82 s** median to first token per chat<br>• **7.48–8.45 tok/s** including questions and first tokens | 🟢 **771/771** token IDs, hidden rows and logit digests matched | [Timings](docs/qwen4-chat.md#three-chats-at-512k) · [Raw runs](runs/qwen4/524288/chat/joint) · [Verify](docs/qwen4.md#check-the-saved-evidence) |
| **100K live chat** | • **1.40 s** to start empty<br>• One 100K message · **17.2 min** to first token, **5.95 GB** peak<br>• **1.96 s** to reopen the saved chat | 🟢 File recovered byte for byte<br>Qwen recalled the test code after restart | [Live test](docs/qwen4-live.md#one-100000-token-message) |
| **300K document recall** | • 25 facts asked two ways · **24/25** direct, **22/25** paraphrased<br>• **21/25** correct both ways · **25/25** at least once<br>• Median **2.62 s** reader setup, then **4.63 s** to first token | 🟢 **46/50** strict (92%)<br>**48/50** contained the requested facts (96%) | [File workflow](docs/qwen4-chat.md#chat-with-a-local-text-file) · Private test data |
| **Cache in RAM vs. on disk** | • Same model and expert reader on 7 short questions<br>• **16.79 GB → 3.56 GB** measured peak | 🟢 **22/22** predictions matched per pass | [Comparison](docs/qwen4-readers.md#isolating-the-kv-cache) |
| **Factual recall** | • **11/14** harder questions answered correctly<br>• Both readers gave the same three wrong cities | 🟡 Recall varies | [Questions and scores](docs/qwen4-questions.md) |
| **Rewind and branch** | • 3 recorded replies after the same 512K history<br>• An optional index made state recovery **3.75–4.29×** faster | 🟢 **557/557** states restored bit for bit<br>**24/24** predictions on new branches matched replay | [Checks](docs/qwen4-rewind.md#what-matched) · [Timings](docs/qwen4-rewind.md#faster-repeated-restores) |
| **Compact autosaves** | • The process wrote **83–89%** fewer bytes during saves in two five-turn tests<br>• Reopening took longer | 🟢 **10/10** restored states and **317/317** predictions matched regular saves | [Measurements](docs/qwen4-saves.md#what-changed-on-disk) · [Try it](docs/qwen4-saves.md#try-it) |
| **Code edit mode** | • 7 replies, including two edits at 512K<br>• Reusing KV blocks cut logical KV reads by **72–73%** on those two edits, with no consistent speedup | 🟢 **3,680/3,680** predictions matched ordinary decoding | [Edit tests](docs/qwen4-edits.md) · [KV reads](docs/qwen4-edits.md#reusing-recent-kv-blocks) |

**300K scoring** · We recovered the document byte for byte after about an hour of preparation. Two replies missed the fact, one omitted a unit and one added a contradiction. We scored against a withheld key. We haven’t compared these 50 answers with stock Qwen4.

The three chats reused one synthetic log. [Building the 512K history](runs/qwen4/524288/chat/audit.json) took **83 minutes** once. Chat rates exclude setup and typing time. Long-reply rates count visible tokens after the first. [Check the prefix](docs/qwen4.md#what-matched).

### Qwen2.5-1.5B

| Feature | Evidence | Status | Proof |
|---|---|---|---|
| **Full attention** | • Baseline reader · **28/28** layers matched at 2M<br>• **12/12** predictions and **1,823,232** logits matched<br>• [**27.65 s**](runs/research/probe-2097152-after.json) median to first prediction after setup<br>• [**0.072 tok/s**](docs/full_reference.md#measured-reader-costs) median generation speed for tokens 2–4<br>• **45.12 GB** of packed KV read per prediction | 🟢 2M verified<br>🔴 Too slow for interactive use<br>🟡 [4M pending](docs/status-attention.md) | [Results](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) · [No replay](docs/attention_checks.md#queries-without-the-token-archive) · [Run](docs/full_reference.md#run-a-checked-build-with-one-command) |
| **Dynamic KV retrieval** | • **210/210** predictions matched full attention at **2M** across **16 prompts**<br>• **0.538 tok/s** with a 16-token cap · **0.409 tok/s** with a 32-token cap<br>• **4.85 GB** peak RAM · **31** full scans | 🟢 IDs, hidden states and logits matched<br>🔴 Too slow for chat | [Method and timings](docs/live_verification.md#sampling-across-the-prefix-at-2m) · [16-token run](runs/dynamic/requests-spread-2097152.json) · [32-token run](runs/dynamic/requests32-spread-2097152.json) |
| **4-bit archive reader** | • Restored all **2,097,152 token IDs** from a **1.62 MB** file<br>• **71.87 tokens/s** median generation with selected text at **1.96 GB peak RAM**<br>• **96/96** synthetic ID lookups correct | 🟢 Save, reopen and query<br>Selected text only | [Results](runs/compact/compact-2097152.json) · [Run](docs/compact_reader.md#run-it-locally) |
| **Lossless storage** | • **4,194,304/4,194,304** IDs restored in order<br>• Checked against **961** Python files | 🟢 Verified | [Results](runs/research/inputs-4194304.json) · [Run](docs/full_reference.md#verify-the-4m-input-without-a-model-forward-pass) |
| **Local KV replay** | • **71/71** sampled states matched bit for bit<br>• At most **1,920** positions replayed per block | 🟢 Verified | [Results](docs/method.md#full-run-on-python-source) · [Run](docs/method.md#continuous-audit-and-restart) |
| **Search across 4M** | • **32/32** synthetic job-ID questions answered correctly<br>• [**552 ms**](docs/replay.md#time-from-question-to-answer) median to answer with Qwen loaded and archive ready<br>• [**61/64**](runs/overnight/semantic-stream.json) passages found by paraphrase (**95.3%**) | 🟢 Tested | [IDs](docs/replay.md) · [Paraphrases](docs/semantic_rewind.md) |

- **Full attention** · We extrapolated beyond Qwen’s 131,072 positions. The test measures numerical agreement. At 2M, [one of three prompts](docs/full_reference.md#what-did-qwen-generate-after-2097152-tokens) produced an immediate end-of-text token.
- **2M dynamic retrieval** · Median time to first output was **15.81 s** and **16.85 s**. Rates count visible tokens and include prompt processing, verification and cleanup. Each set of eight questions excludes setup and one warmup. The 210 matches include 10 stop tokens.
- **[Fast reader at 65K and 130K](docs/fast_reader.md)** · At 130K, selecting pages and rereading source lines reached **19.06 tokens/s** at **3.83 GB peak**. It answered **96/96** synthetic ID lookups and guessed on **8/8** missing IDs. Outputs differ from full attention.
- **[Verified generation at 65K and 130K](docs/dynamic_kv.md#four-prompts-inside-qwens-context-window)** · **19.90 tok/s** at 65K and **12.78 tok/s** at 130K. Medians cover tokens 2–64 on three prompts per size, including positions after a stop. With a fourth control prompt, **512/512** IDs and logit digests matched stock Qwen.

### Long-term memory

| Feature | Evidence | Status | Proof |
|---|---|---|---|
| **Conversation history** | • Private archive · **28,675 messages**, **8.22M tokens**<br>• Citations reopen the original text byte for byte | 🟢 Verified | [Results](docs/memory_system.md#benchmark-snapshot) · [Try it](docs/memory_system.md#quick-start) |
| **Answers from memory** | • **84.4%** on LongMemEval-S<br>• **71.7%** on LoCoMo | 🟢 Benchmarked | [Scores](docs/benchmarks.md#reliable-long-term-memory-goal-1) · [Run](docs/memory_system.md#strong-reader-evaluation-through-codex-cli-public-benchmarks-only) |

- **Memory scores** · LongMemEval-S and LoCoMo used an external reader and a separate judge. The 95.3% result measures passage retrieval.

## Citation

If you use or improve this project, please cite [KV Rebuild](CITATION.cff).
