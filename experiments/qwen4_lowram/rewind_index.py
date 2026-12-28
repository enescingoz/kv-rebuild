"""Optional exact correction index for repeated Qwen4 reply rewind.

A bulk FP16 matrix product predicts the BF16 bit patterns at each GDN
projection. Two bits per output encode copy, +1, -1 or an exceptional raw
16-bit value. Reapply the corrections before convolution. A prefix sum over
16-element words locates the exceptions for any prefix of the reply.
"""

import io
import json
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
from mlx_vlm.models.quantized_verifier import optimized_affine_linear

from .history import sha
from .rewind import GDN, _project, save_tensors

FORMAT = "qwen4-rewind-f16-repair-1"
WIDTH = 8192


@lru_cache(maxsize=1)
def _kernels():
    def kernel(name, inputs, body):
        return mx.fast.metal_kernel(
            name="rewind_" + name,
            input_names=inputs,
            output_names=["out"],
            source="uint i = thread_position_in_grid.x;\n" + body,
        )

    encode = kernel(
        "encode",
        ["target", "guess"],
        """
        int d = int(target[i]) - int(guess[i]);
        uint c = d == 0 ? 0u : (d == 1 ? 1u : (d == -1 ? 2u : 3u));
        uint lane = thread_index_in_simdgroup;
        uint bits = c << (2 * (lane & 15));
        uint lo = simd_or(lane < 16 ? bits : 0u);
        uint hi = simd_or(lane >= 16 ? bits : 0u);
        if (lane == 0) {
            out[i >> 4] = lo;
            out[(i >> 4) + 1] = hi;
        }
    """,
    )
    count = kernel(
        "counts",
        ["codes"],
        """
        uint w = codes[i];
        out[i] = popcount(w & (w >> 1) & 0x55555555u);
    """,
    )
    # Subtract the number of remaining escapes in this word, including
    # the current lane, from the inclusive total through the entire word.
    rank = """
        uint w = codes[i >> 4];
        uint shift = 2 * (i & 15);
        uint c = (w >> shift) & 3;
        uint mask = w & (w >> 1) & 0x55555555u;
        uint slot = ends[i >> 4] - popcount(mask >> shift);
    """
    write = kernel(
        "literals",
        ["target", "codes", "ends"],
        rank
        + """
        if (c == 3) out[slot] = target[i];
    """,
    )
    repair = kernel(
        "correct",
        ["guess", "codes", "ends", "raw"],
        rank
        + """
        ushort x = guess[i];
        out[i] = c == 3 ? raw[min(slot, uint(raw_shape[0] - 1))]
                        : ushort(x + uint(c == 1) - uint(c == 2));
    """,
    )
    return encode, count, write, repair


def _invoke(kernel, inputs, size, shape, dtype):
    return kernel(
        inputs=inputs,
        output_shapes=[shape],
        output_dtypes=[dtype],
        grid=(size, 1, 1),
        threadgroup=(256, 1, 1),
    )[0]


def _ends(codes):
    counts = _invoke(_kernels()[1], [codes], codes.size, codes.shape, mx.uint32)
    return mx.cumsum(counts)


def _pack(target, guess):
    if (
        target.shape != guess.shape
        or target.dtype != mx.uint16
        or guess.dtype != mx.uint16
        or not target.size
        or target.size % 32
    ):
        raise ValueError("Expected aligned pairs of 16-bit patterns")
    encode, _, write, _ = _kernels()
    codes = _invoke(
        encode, [target, guess], target.size, (target.size // 16,), mx.uint32
    )
    ends = _ends(codes)
    total = int(ends[-1].item())
    # Bind a nonempty buffer even for an all-copy block.
    raw = (
        _invoke(write, [target, codes, ends], target.size, (total,), mx.uint16)
        if total
        else mx.zeros((1,), mx.uint16)
    )
    return codes, ends, raw


def _correct(guess, row):
    codes, ends, raw = row
    if (
        not guess.size
        or guess.dtype != mx.uint16
        or guess.size > codes.size * 16
        or ends.shape != codes.shape
        or codes.dtype != mx.uint32
        or ends.dtype != mx.uint32
        or not raw.size
        or raw.dtype != mx.uint16
    ):
        raise ValueError("Invalid correction range or layout")
    return _invoke(
        _kernels()[3], [guess, codes, ends, raw], guess.size, guess.shape, mx.uint16
    )


def predict(pr, x):
    """Use the same bulk kernel even at an early cut. Pad with zeros only."""
    if (
        x.ndim != 3
        or x.shape[0] != 1
        or x.shape[2] != 2048
        or x.dtype != mx.bfloat16
        or (pr.mode, pr.bits, pr.group_size) != ("affine", 8, 64)
        or pr.weight.shape != (WIDTH, 512)
        or "bias" in pr
    ):
        raise ValueError("Unexpected Qwen4 QKV projection")
    n = x.shape[1]
    if n % 32:
        x = mx.pad(x, [(0, 0), (0, -n % 32), (0, 0)])
    y = mx.quantized_matmul(
        x.astype(mx.float16),
        pr.weight,
        pr.scales.astype(mx.float16),
        pr.biases.astype(mx.float16),
        group_size=64,
        bits=8,
        transpose=True,
    )
    return y[:, :n].astype(mx.bfloat16).view(mx.uint16)


def _gate(pr, x):
    """Batch independent groups of four gate projections in one dispatch."""
    n = x.shape[1]
    if n % 4:
        x = mx.pad(x, [(0, 0), (0, -n % 4), (0, 0)])
    y = optimized_affine_linear(pr, x.reshape(-1, 4, 2048))
    if y is None or y.shape[2] != 32:
        raise ValueError("Unsupported gate layout")
    return y.reshape(1, -1, 32)[:, :n]


class CorrectionIndex:
    """Build once, reuse across cuts of one particular immutable tape."""

    def __init__(self, tape, rows):
        self.tape = tape
        self.rows = rows

    @classmethod
    def build(cls, tape, layer_at):
        if not 1 <= tape.length <= 4096:
            raise ValueError("Index requires between 1 and 4096 consumed IDs")
        rows = {}
        for i in GDN:
            x = tape.tensors[f"x.{i}"]
            pr = layer_at(i).in_proj_qkv
            target = _project(pr, x).view(mx.uint16)
            guess = predict(pr, x)
            rows[i] = _pack(target, guess)
            if not mx.array_equal(_correct(guess, rows[i]), target).item():
                raise ArithmeticError(f"Projection mismatch at layer {i}")
        return cls(tape, rows)

    def projector(self, tape, i, layer):
        if self.tape is not tape:
            raise ValueError("Wrong rewind tape")

        def project(pr, x):
            if pr is layer.in_proj_qkv:
                return _correct(predict(pr, x), self.rows[i]).view(mx.bfloat16)
            return _gate(pr, x)

        return project

    def save(self, path):
        path = Path(path)
        tensors = {}
        for i, (codes, _, raw) in self.rows.items():
            tensors[f"codes.{i}"], tensors[f"raw.{i}"] = codes, raw
        meta = {"format": FORMAT, "tape": self.tape.checksum}
        return save_tensors(path, tensors, meta)

    @classmethod
    def open(cls, tape, folder):
        meta = json.loads((folder / "index.json").read_bytes())
        return cls.load(tape, folder / "corrections.safetensors", meta["index_sha256"])

    @classmethod
    def load(cls, tape, path, checksum):
        data = Path(path).read_bytes()
        if sha(data) != checksum:
            raise ValueError("Correction index checksum mismatch")
        tensors, meta = mx.load(
            io.BytesIO(data), format="safetensors", return_metadata=True
        )
        if meta != {"format": FORMAT, "tape": tape.checksum}:
            raise ValueError("Correction index belongs to a different tape or format")
        if set(tensors) != {f"{k}.{i}" for i in GDN for k in ("codes", "raw")}:
            raise ValueError("Incomplete correction index")
        n = tape.length
        if not 1 <= n <= 4096:
            raise ValueError("Invalid correction index length")
        rows = {}
        for i in GDN:
            codes, raw = tensors[f"codes.{i}"], tensors[f"raw.{i}"]
            if (
                codes.shape != (n * WIDTH // 16,)
                or codes.dtype != mx.uint32
                or raw.ndim != 1
                or raw.dtype != mx.uint16
            ):
                raise ValueError("Invalid correction buffers")
            rows[i] = codes, _ends(codes), raw
        mx.eval(rows)
        for _, ends, raw in rows.values():
            if raw.size != max(1, int(ends[-1].item())):
                raise ValueError("Incorrect number of literal values")
        return cls(tape, rows)
