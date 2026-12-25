# KV Rebuild

[@tactical_nook’s 4M test](https://x.com/tactical_nook/status/2135265493003153598) reported [7 MB of active key–value (KV) cache](https://pbs.twimg.com/media/HaH8gDoWEAAR2pd.png?name=orig). We built KV Rebuild to test that target on a laptop and keep old passages searchable after they leave the cache.

> We streamed **4,194,304 tokens** of Python through **Qwen2.5-1.5B on an M5 MacBook Air** at **3.44 GB peak RAM**. With local attention, the active cache and archive together used **5.57 MB**, below the **7 MB** target. We recovered **every input token** and rebuilt past local KV states on demand.
>
> At **1,310,720 tokens**, we ran **full attention**. The model and full cache would take an estimated **40.67 GB** in RAM. Loading one layer at a time from disk kept peak inference RAM at **2.25 GB**. We matched **all 12 tested predictions exactly** without rerunning the entire history for each question.
>
> **Open source. Reproducible. No retraining required.**

| Tokens · attention | Full attention in RAM (est.) | KV Rebuild peak RAM | Context storage |
|---|---:|---:|---|
| [1,310,720 · Full](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) | 🔴 **40.67 GB** | 🟢 [**2.25 GB**](runs/research/probe-1310720-after.time) | **28.20 GB** KV on disk |
| [4,194,304 · Local](docs/method.md#memory-at-4m-tokens) | 🔴 **123.35 GB** | 🟢 [**3.44 GB**](runs/continuous.time) | **5.57 MB** archive + active KV |

- **4M local attention** · **2.93 MB** for the token archive + **2.64 MB** for 92 active positions. A [full BF16 KV cache](docs/method.md#memory-at-4m-tokens) alone would take **120.26 GB**.
- **RAM** · Estimates include model weights and full KV. Measured process peaks include runtime overhead and exclude the system file cache.

## What have we verified?

| Feature | Evidence | Status | Proof |
|---|---|---|---|
| **Full attention** | • **28/28** layers matched at 1.31M<br>• **12/12** predictions and **1,823,232** logits matched<br>• [**11.31 s**](runs/research/probe-1310720-after.json) median to first prediction after setup<br>• **28.20 GB** of packed KV read per prediction | 🟢 1.31M verified<br>🟡 [4M in progress](docs/status-attention.md) | [Results](docs/full_reference.md#dense-extensions-beyond-the-1m-anchor) · [Run](docs/full_reference.md#run-a-checked-build-with-one-command) |
| **Lossless storage** | • **4,194,304/4,194,304** IDs restored in order<br>• Checked against **961** Python files | 🟢 Verified | [Results](runs/research/inputs-4194304.json) · [Run](docs/full_reference.md#verify-the-4m-input-without-a-model-forward-pass) |
| **Local KV replay** | • **71/71** sampled states matched bit for bit<br>• At most **1,920** positions replayed per block | 🟢 Verified | [Results](docs/method.md#full-run-on-python-source) · [Run](docs/method.md#continuous-audit-and-restart) |
| **Search across 4M** | • **32/32** synthetic job-ID questions answered correctly<br>• [**552 ms**](docs/replay.md#time-from-question-to-answer) median to answer with Qwen loaded and archive ready<br>• [**61/64**](runs/overnight/semantic-stream.json) passages found by paraphrase (**95.3%**) | 🟢 Tested | [IDs](docs/replay.md) · [Paraphrases](docs/semantic_rewind.md) |
| **Conversation history** | • Private archive · **28,675 messages**, **8.22M tokens**<br>• Citations reopen the original text byte for byte | 🟢 Verified | [Results](docs/memory_system.md#benchmark-snapshot) · [Try it](docs/memory_system.md#quick-start) |
| **Answers from memory** | • **84.4%** on LongMemEval-S<br>• **71.7%** on LoCoMo | 🟢 Benchmarked | [Scores](docs/benchmarks.md#reliable-long-term-memory-goal-1) · [Run](docs/memory_system.md#strong-reader-evaluation-through-codex-cli-public-benchmarks-only) |

- **Memory scores** · LongMemEval-S and LoCoMo used an external reader and a separate judge. The 95.3% result measures passage retrieval.
- **Full attention** · We extrapolated beyond Qwen’s 131,072 positions. Predictions matched the reference even when the model repeated itself.

<details>
<summary>What did our first 4M cache-only test recover?</summary>

In a separate [cache-only test](docs/kv-only.md#one-continuous-stream), we hid five codes in 4M synthetic tokens. The selector kept five passages.

- [**5/5** codes](runs/kv_only/stream.json) recovered with the original questions.
- [**3/5**](runs/kv_only/replay.json) recovered after rewording.
- [**0/5**](docs/kv-only.md#test-recall-after-a-restart) recovered after removing those passages.

That test measured recall of five facts. The lossless archive keeps every input ID. Its size depends on the input. [Random IDs](docs/method.md#storage-and-validation) needed **9.03 MB** for the archive alone.

</details>

## Citation

Please cite [KV Rebuild](CITATION.cff).
