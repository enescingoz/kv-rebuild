# How closely does local attention match stock Qwen?

On the same 8,192 input positions, the local version and stock Qwen2.5-1.5B chose different next tokens **1,333 times (16.27%)**. A second run reproduced the disagreement count in every block. This is one Python prefix. The result measures the model's predictions for that input and cannot estimate general question-answering accuracy.

| First choice matched the actual next token | Count | Rate |
|---|---:|---:|
| Stock MLX-LM with full attention | 7,163 / 8,192 | 87.44% |
| Modified local attention | 6,398 / 8,192 | 78.10% |

## What the script measures

1. Rebuild the original 4,194,304-token Python archive and verify every ID against the regenerated input. Check the input digest and storage counts against the [4M audit](../runs/continuous.json).
2. Feed both paths the same first 8,192 IDs, 64 at a time. Both use the same BF16 base weights. Stock MLX-LM keeps all preceding positions. The local model retains four opening positions and 24 recent positions between blocks, with compact rotary positions.
3. At each position, compare the most likely next token. Use the following source token as the target, including token 8,193 for the final prediction. Always supply the actual source as the next input to prevent errors from accumulating.
4. Compare new BF16 keys, values and final hidden states for each block. The local code stores unrotated keys. For this comparison only, apply stock rotary coordinates to the local keys before checking them against stock keys. The local model keeps its original attention rule. The first block matches exactly. By the second block the tensors differ.
5. Separately compare archive reconstruction with the uninterrupted **local** state at five blocks ending at 64, 128, 2,048, 4,096 and 8,192 tokens. All five match. These checks do not count as additional independent samples in the 71-block audit.

A conventional BF16 cache of all positions takes 224 MiB at 8,192 tokens. Extending the same shape to 4,194,304 positions would require 112 GiB. That figure is an extrapolation. The [base configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/8faed761d45a263340a0528343f099c05c9a4323/config.json) specifies 131,072 positions. Only the local model processed the entire 4M sequence in our audit.

## Reproduce

Use the [project setup](method.md#reproduce) and run from the project root.

```sh
python experiments/compare_dense.py --out results/dense.json
```

[Script](../experiments/compare_dense.py) · [Recorded counts for all 128 blocks](../runs/comparisons/dense.json) · [Local reconstruction method](method.md)
