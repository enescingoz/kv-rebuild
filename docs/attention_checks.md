# What can we check at four million positions?

**Both attention paths passed 16 synthetic cases at 4,194,304 positions.** The [whole-model comparison](extended_cache.md) still ends at 262,144. The [real 4M run](first_layer.md) used Qwen’s first layer only.

## Does the GPU read the right rows?

We tested the attention operation with keys and values whose expected outputs we can compute by hand. Both readers use MLX Metal. A known answer can catch an error they share.

| Synthetic BF16 history | Full-width mismatches | Split-head mismatches | Wrong values with mask disabled | Peak process |
|---|---:|---:|---:|---:|
| [2,048 positions](../runs/research/mix-2048.json) | 0 | 0 | 24 | [0.14 GB](../runs/research/mix-2048.time) |
| [4,194,304 positions](../runs/research/mix-4194304.json) | 0 | 0 | 24 | [4.43 GB](../runs/research/mix-4194304.time) |

- **Coverage** · 1,694,208 values per path at each length. Only 23,904 expected values were nonzero. The inputs include distinct rows near the start, midpoint, end, and the second KV head’s 2 GiB byte boundary. Each head has 512 spare positions.
- **Dominant keys** · For widths 1, 5, 6, 7, 8, 9 and 512, a query component of 64 selects a matching key of 64. At scale 1/√128, other key weights round to zero. A stronger key of 96 in the new suffix must change the output only once visible. Disabling the causal mask for width 8 should change exactly 24 values.
- **Equal keys** · For widths 1 and 6, two equal maxima must average two known vectors across all 128 channels. One pair becomes visible partway through the suffix.
- **Limits** · The 4M cache allocation was 4,295,491,584 bytes. There were no weights, language prompts, or other decoder layers in this test. A pass covers only these specific patterns, lengths and query shapes.

## Can we process two consecutive blocks at once?

The [paired experiment](../experiments/paired_attention.py) tested one KV head and six query heads with random nonzero BF16 inputs. We compared two causal 512-row attention calls with a single 1,024-row call. Each median uses six measurements in alternating order after warmup.

| Earlier positions | Two calls | One call | Differences per repeat | Process peak |
|---|---:|---:|---:|---:|
| [2,048](../runs/research/paired-attn-2048.json) | 3.87 ms | 3.52 ms | 0/786,432 | [Log](../runs/research/paired-attn-2048.time) |
| [786,432](../runs/research/paired-attn-786432.json) | 570 ms | 749 ms | 0/786,432 | [Log](../runs/research/paired-attn-786432.time) |

Changing only the second half’s values changed all 393,216 second-half outputs and zero first-half outputs. The longer test was slower with one call, so the builder still uses 512 rows. These single-device timings exclude projections, file reads and most of the model.

## Can a build stop between layers?

Use [the builder](../experiments/segmented_dense.py) with `--layer-budget N` to compute at most N more segment layers. The command saves the last completed layer even between regular checkpoints. It exits successfully on a planned stop. Only a finished target produces the requested output report. Reuse the same command with `--resume` and check for the report before starting a reader. Run one writer per directory.

| 2,048-token test | Verified result | Process peaks |
|---|---|---|
| [Four budgeted passes](../runs/research/budget-check.json) | Packed manifest identical to the [uninterrupted build](../runs/research/segment-smoke.json) | [7](../runs/research/budget-0.time), [21](../runs/research/budget-1.time), [9](../runs/research/budget-2.time) and [19](../runs/research/budget-3.time) layer steps |
| [Reopened reader](../runs/research/budget-probe.json) | 12/12 predictions and complete score vectors matched | [1.20 GB](../runs/research/budget-probe.time) |
| [Full-width audit from zero](../runs/research/budget-ref.json) | All 28 layers and 12/12 predictions matched | [0.72 GB](../runs/research/budget-ref.time) |
| [Full-width audit from a 1,024-token anchor](../runs/research/budget-anchored.json) | Verified the anchor and recomputed the last 1,024 positions | [0.74 GB](../runs/research/budget-anchored.time) |

## Which hidden rows matched?

The builder now saves a digest of the BF16 hidden rows at each layer checkpoint. The [additional audit](../experiments/hidden_audit.py) compares whole segments of **final-layer** rows before normalization, then checks selected normalized blocks and one vocabulary vector per block. It excludes the 43 private prompt and continuation rows.

| Reference checkpoint | Raw final rows checked | Normalized 512-row blocks | Logit values | Audit peak |
|---|---:|---:|---:|---:|
| [From zero](../runs/research/final-rows-small.json) | 2,048/2,048 | 4 | 607,744 | [Log](../runs/research/final-rows-small.time) |
| [After anchor](../runs/research/final-rows-anchor.json) | 1,024/1,024 new | 2 | 303,872 | [Log](../runs/research/final-rows-anchor.time) |
| [Earlier 262,144 run](../runs/research/final-rows-262144.json) | No saved raw build digests | 257 | 39,047,552 | [Log](../runs/research/final-rows-262144.time) |

- Every comparison matched by digest. In the older run we checked 256 blocks through 131,072 against stock MLX-LM, then the single block ending at 262,144 against the packed build. The intervening blocks were **not checked**.
- Use `--require-all` to require raw digests for every recomputed position. The [tests](../experiments/test_hidden_audit.py) reject a changed interior byte and incomplete coverage. The audit uses the same Metal runtime and checkpoint as the original run.

## Reproduce

Run on [Apple Silicon](method.md). The marker and timing tests need no model. Capture peaks with `/usr/bin/time -lo results/NAME.time` before each command.

```bash
mkdir -p results
for n in 2048 4194304; do
  python experiments/attention_markers.py --tokens "$n" --out "results/mix-$n.json"
done
for n in 2048 786432; do
  python experiments/paired_attention.py --prefix "$n" --out "results/paired-attn-$n.json"
done
```

Use the [stock and packed controls](full_reference.md#reproduce) generated locally with matching runtimes and inputs. The example uses published controls to check the original configuration.

```bash
ref=runs/research/segment-reference.json
dir=results/budget
build=results/budget.json
probe=results/budget-probe.json
for n in 7 21 9 19; do
  python experiments/segmented_dense.py --native "$ref" --tokens 2048 --segment 1024 \
    --checkpoint-layers 1 --layer-budget "$n" --directory "$dir" --resume --out "$build"
done
python experiments/packed_probe.py --directory "$dir" --build "$build" --after \
  --reference runs/research/probe-2048-after.json --out "$probe"
for mode in fresh anchored; do
  extra=()
  if [ "$mode" = anchored ]; then
    extra=(--anchor runs/research/stock-1024.json --directory "$dir")
  fi
  python experiments/streamed_reference.py --build "$build" --probe "$probe" --direct \
    --checkpoint "results/$mode" "${extra[@]}" --out "results/$mode.json"
  python experiments/hidden_audit.py --native "$ref" --build "$build" --require-all \
    --reference "results/$mode.json" --checkpoint "results/$mode" --out "results/$mode-rows.json"
done
```

For the [262,144-token check](extended_cache.md#independent-check), retain the original full-width audit checkpoint and pass its directory and matching local reports to `hidden_audit.py`. Omit `--require-all` for older builds that lack raw digests.
