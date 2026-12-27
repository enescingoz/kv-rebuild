"""A two-position read of the original six-bit Qwen4 vocabulary weights."""

from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="q4_6bit_pair",
        input_names=["x", "weights", "scales", "biases"],
        output_names=["out"],
        source="""
    // Each SIMD group handles two vocabulary entries. The two elements in
    // each float2 are *positions* and have independent FP32 reductions.
    uint lane = thread_index_in_simdgroup;
    uint row = (thread_position_in_grid.x / 32) * 2;
    const device uchar* packed = (const device uchar*) weights;
    float2 values[2] = {};
    for (uint chunk = 0; chunk < 2048; chunk += 256) {
        uint first = chunk + lane * 8;
        float2 a[8];
        for (uint j = 0; j < 8; ++j)
            a[j] = float2(float(x[first+j]), float(x[2048+first+j]));
        float2 sum = (a[0]+a[1]+a[2]+a[3]) + (a[4]+a[5]+a[6]+a[7]);
        for (uint r = 0; r < 2; ++r) {
            const device uchar* cur = packed + (row+r)*1536 + (first/4)*3;
            float2 dot = 0;
            // Four weights occupy three bytes. The middle two cross byte
            // boundaries. Keep their low and high terms in the same order
            // as the single-position projection, including intermediate sums.
            for (uint j = 0; j < 8; j += 4) {
                const device uchar* p = cur + 3 * (j / 4);
                dot += a[j]   * float(p[0] & 63);
                dot += a[j+1] * float(p[0] >> 6);
                dot += a[j+1] * float((p[1] & 15) << 2);
                dot += a[j+2] * float(p[1] >> 4);
                dot += a[j+2] * float((p[2] & 3) << 4);
                dot += a[j+3] * float(p[2] >> 2);
            }
            uint g = (row+r)*32 + first/64;
            values[r] += fma(float(scales[g]), dot, sum * float(biases[g]));
        }
    }
    for (uint j = 0; j < 2; ++j) {
        float2 y = simd_sum(values[j]);
        if (lane == 0) {
            out[row+j] = bfloat(y.x);
            out[weights_shape[0]+row+j] = bfloat(y.y);
        }
    }
    """,
        compile_options={"math_mode": "safe"},
    )


def paired_logits(head, x):
    """Preserve both full logit rows. No vocabulary filtering or requantization."""
    n = head.weight.shape[0]
    if (
        mx.__version__ != "0.32.5"
        or mx.device_info()["architecture"] != "applegpu_g17g"
        or x.shape != (1, 2, 2048)
        or x.dtype != mx.bfloat16
        or (head.mode, head.group_size, head.bits) != ("affine", 64, 6)
        or "bias" in head
        or head.weight.dtype != mx.uint32
        or head.weight.shape != (n, 384)
        or not 0 < n <= 248320
        or n % 4
        or any(
            t is None or t.shape != (n, 32) or t.dtype != mx.bfloat16
            for t in (head.scales, head.biases)
        )
    ):
        raise ValueError("Expected the M5 six-bit vocabulary projection")
    return _kernel()(
        inputs=[x, head.weight, head.scales, head.biases],
        output_shapes=[(1, 2, n)],
        output_dtypes=[mx.bfloat16],
        grid=(n // 2 * 32, 1, 1),
        threadgroup=(64, 1, 1),
    )[0]
