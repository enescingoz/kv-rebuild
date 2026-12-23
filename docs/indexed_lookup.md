# Finding an exact ID in 4,194,304 tokens

**1,024/1,024 queries returned the unique expected token offset.** The [CPU experiment](../runs/dev/indexed.json) used a tokenizer and a sorted index. It ran zero model forward passes. The answer test below scores Qwen separately.

| Search on a ready archive | Queries | Median | p95 |
|---|---:|---:|---:|
| Index, all queries | 1,024 | 4.67 ms | 9.50 ms |
| Index, paired subset | 16 | 5.59 ms | 15.48 ms |
| Scan, same subset | 16 | 317.60 ms | 1,240.99 ms |

- **2,986,220 bytes** for the 2,953,368-byte tape and 32,852-byte index. The figure excludes model weights, active KV, temporary buffers and runtime overhead.
- **22.71 s** to prepare and pack the fixture after loading the tokenizer. Building the index from the sealed tape took **2.63 s**. Reopening the serialized index in memory took **7.18 ms**. Checking the round-trip token digest was separate.
- Search time includes candidate verification and page decompression. It starts with an encoded key and excludes setup and answer generation. The two methods alternate order on the first 16 queries. One run on a shared machine, with substantial variation in scan latency.

## Did Qwen actually answer?

| Reader | Correct | Median to answer | p95 |
|---|---:|---:|---:|
| Reread 25 nearby tokens | **1,024/1,024** | **397 ms** | 715 ms |
| Reread, paired subset | 8/8 | 378 ms | — |
| Rebuild local KV, same subset | 8/8 | 1,753 ms | 1,907 ms |

- [Qwen2.5-1.5B BF16](../runs/dev/answers.json) generated all 487 six-digit codes and 537 colors correctly by rereading. Eight questions also went through local KV reconstruction. Those eight include four codes and four colors.
- The [whole answer benchmark](../runs/dev/answers.time) peaked at 3.46 GB on macOS. The run shared the laptop with development work. Its own retrieval-only median was 5.43 ms. The search-only table uses a separate CPU run.
- The grader requires the entire six-digit code, or the first color field up to a period or newline. Color responses can contain extra generated text after the field.
- The index stored positions and fingerprints. The model still had to read and generate each field. The IDs are new, the wording follows the original template, and these results say little about paraphrases.

## What's in the index?

- The [builder](../experiments/indexed_lookup.py) reads the tape without access to the record generator. It indexes every eight-token sequence beginning with the two tokens for ` job ZX`. A key can cross a 65,536-token page boundary.
- Each entry contains a four-byte key fingerprint and a four-byte token offset. The header identifies the prefix, key width and tape digest. A checksum covers the header and entries.
- Every match requires all eight original token IDs to agree. Collisions can add reads. Duplicates return all matching offsets. The index stores no answer fields.
- The fixed prefix and width are supplied up front. Other identifiers need a suitable schema or a scan. The namespace here is synthetic and sparse.

## How we scored it

1. Insert 4,096 synthetic records into Python source at one random position per 1,024 tokens. The [record generator](../experiments/readback.py) uses a fresh seed derived from commit `58355fc`. Confirm the decoded archive's SHA-256 against the input token array.
2. Use the sealed archive's digest to sample 1,024 records without replacement. The sample has 487 code and 537 color queries, sharing zero keys with the original [32 lookups](../runs/readback.json). These are fresh keys within the same template family.
3. Search by identifier alone. Compare each list of hits with the single expected offset independently computed from the injected span. Also compare the paired subset with a full scan.
4. For the optional model test, use [the same question and grading rules](replay.md) on those queries. Rereading uses four opening tokens and 25 tokens around the hit, then a 31- or 34-token prompt and five feedback positions to generate six tokens. That totals 65 or 68 model input positions per answer. The paired reconstruction on the first eight queries instead processes up to 1,920 historical positions before the same prompt and feedback. Compare those eight with the matching first eight rereads. Answer timing includes lookup, context setup and generation with the model loaded.

## Reproduce

Follow the [setup instructions](method.md#reproduce). Choose fresh result paths.

```sh
mkdir -p results
python experiments/indexed_lookup.py --out results/indexed.json
python experiments/indexed_lookup.py --answers 1024 --pairs 8 --scan 0 --out results/answers.json
```
