"""Lossless BF16 prefix packing with Metal expansion before stock attention."""

import json
import shutil
import tempfile
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import numpy as np

from dense_archive import cache_file
from native import LAYERS


@lru_cache(maxsize=1)
def kernel():
    return mx.fast.metal_kernel(
        name="expand_prefix",
        input_names=["payload", "codes", "patch", "tail", "base", "starts"],
        output_names=["out"],
        source="""

        uint j = thread_position_in_grid.x;
        uint head = thread_position_in_grid.y;
        uint n = payload_shape[1] >> 2;
        uint m = tail_shape[2] * 32;
        uint dst = head*((n+m+16383) & ~16383u) + j;
        device ushort4* result = (device ushort4*)out;
        if (j >= n) {
            result[dst] = ((const device ushort4*)tail)[head*m + j-n];
            return;
        }
        uint i = head*n + j;
        ushort4 bits = ushort4(((const device uchar4*)payload)[i]);
        ushort e = ((const device ushort*)codes)[i];
        ushort4 exp = (ushort4(e) >> ushort4(0,4,8,12)) & ushort(15);
        ushort4 actual = exp + ushort(base[0]);
        if (any(exp == ushort(15))) {
            for (uint k=0;k<4;k++) if (exp[k] == 15) {
                uint lo=min(starts[i >> 8], uint(patch_shape[0]-1));
                while (lo+1 < patch_shape[0] && patch[2*lo] < 4*i+k) ++lo;
                actual[k] = patch[2*lo+1];
            }
        }
        result[dst] = (bits & ushort(127)) | ((bits & ushort(128))<<8) | (actual<<7);
    """,
    )


def pack(x):
    """Save sign and mantissa verbatim. Code 15 indexes a sparse exponent list."""
    if x.dtype != np.uint16 or not x.size or x.size % 256:
        raise ValueError("Expected a full pair of 128-wide BF16 heads")
    flat = x.reshape(-1)
    exp = (flat >> 7).astype(np.uint8)
    base = int(
        np.argmax(
            np.convolve(
                np.bincount(exp, minlength=256), np.ones(15, dtype=int), "valid"
            )
        )
    )
    payload = ((flat & 127) | ((flat >> 8) & 128)).astype(np.uint8).reshape(2, -1)
    code = exp - base
    bad = np.flatnonzero(code >= 15)
    patch = np.full((len(bad) + 1, 2), 0xFFFFFFFF, dtype=np.uint32)
    patch[:-1, 0] = bad
    patch[:-1, 1] = exp[bad]
    code[bad] = 15
    codes = code[::2] | (code[1::2] << 4)
    data = [
        mx.array(v)
        for v in (
            payload,
            codes,
            patch,
            np.array([base], np.uint32),
            np.searchsorted(bad, np.arange(0, len(flat), 1024)).astype(np.uint32),
        )
    ]
    mx.eval(data)
    return data


def expand(data, tail):
    payload, codes, patch, base, starts = data
    # Round the allocation up so successive decode steps reuse Metal buffers.
    # Match the head stride in expand_prefix and slice away every unused row.
    total = payload.shape[1] // 128 + tail.shape[2]
    return kernel()(
        inputs=[payload, codes, patch, tail.view(mx.uint16), base, starts],
        grid=(total * 32, 2, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 2, ((total + 511) // 512) * 512, 128)],
        output_dtypes=[mx.uint16],
    )[0].view(mx.bfloat16)[:, :, :total, :]


FILE = "resident.safetensors"


def load_qwen(path):
    """Load just the tied Qwen2 model and the same raw tokenizer as stock."""
    from mlx_lm.models.qwen2 import Model, ModelArgs
    from tokenizers import Tokenizer

    args = ModelArgs.from_dict(json.loads((path / "config.json").read_bytes()))
    if (
        args.model_type,
        args.num_hidden_layers,
        args.num_attention_heads,
        args.num_key_value_heads,
        args.hidden_size,
        args.tie_word_embeddings,
    ) != ("qwen2", 28, 12, 2, 1536, True):
        raise ValueError("Expected Qwen2.5-1.5B")
    net = Model(args)
    net.load_weights(str(path / "model.safetensors"))
    net.eval()
    mx.eval(net.parameters())
    if net.model.embed_tokens.weight.dtype != mx.bfloat16:
        raise ValueError("Expected BF16 weights")
    return net.model, Tokenizer.from_file(str(path / "tokenizer.json"))


def build(root):
    """Prepare the derived cache without loading the model."""
    from dense_archive import DenseArchive

    root = Path(root)
    dest = root / FILE
    if dest.exists():
        raise FileExistsError(dest)
    info = json.loads((root / "manifest.json").read_bytes())["identity"]
    archive = DenseArchive(root, info)
    items = {}
    for i in range(LAYERS):
        for k in "kv":
            values = np.fromfile(cache_file(root, i, k), dtype="<u2")
            if values.size != archive.size * 256:
                raise ValueError("Bad layer size")
            for b, part in enumerate(pack(values)):
                items[f"{i}{k}{b}"] = part
    if (
        shutil.disk_usage(root).free
        < sum(x.nbytes for x in items.values()) + 2_000_000_000
    ):
        raise OSError("Insufficient space for resident cache")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / FILE
        mx.save_safetensors(str(out), items)
        out.rename(dest)
    return dest.stat().st_size


def validate(data, n, expected):
    payload, codes, patch, base, starts = data
    size = n * 256
    if not (
        payload.shape == (2, size // 2)
        and codes.shape == (size // 2,)
        and base.shape == (1,)
        and starts.shape == ((size + 1023) // 1024,)
        and patch.ndim == 2
        and patch.shape[1] == 2
        and 0 < patch.shape[0] <= size + 1
        and [v.dtype for v in data]
        == [mx.uint8, mx.uint8, mx.uint32, mx.uint32, mx.uint32]
    ):
        raise ValueError("Invalid resident cache dimensions")
    # Verify all expanded words without a float conversion or hashing padding.
    x = expand(data, mx.zeros((1, 2, 1, 128), mx.bfloat16))
    bits = np.asarray(x.view(mx.uint16))
    h = sha256()
    for head in range(2):
        h.update(bits[0, head, :n])
    if h.hexdigest() != expected:
        raise ValueError("Resident KV differs from dense archive")


class Prefix:
    def __init__(self, n, pair):
        self.n = n
        self.pair = pair
        self.reset()

    def reset(self):
        self.tail = None
        self.offset = self.n

    def update_and_fetch(self, k, v):
        self.offset += k.shape[2]
        if self.tail is None:
            self.tail = (k, v)
        else:
            self.tail = tuple(
                mx.concatenate([x, y], axis=2) for x, y in zip(self.tail, (k, v))
            )
        return tuple(expand(d, t) for d, t in zip(self.pair, self.tail))


def resident(archive):
    path = archive.root / FILE
    if not path.exists():
        raise FileNotFoundError(
            "Run kv_rebuild.py pack SESSION before using resident mode"
        )
    hashes = json.loads((archive.root / "manifest.json").read_bytes())["layer_sha256"]
    items = mx.load(str(path))
    mx.eval(items)
    archive.bytes_read += path.stat().st_size
    caches = []
    for i in range(LAYERS):
        pair = []
        for k, expected in zip("kv", hashes[i], strict=True):
            data = [items[f"{i}{k}{b}"] for b in range(5)]
            validate(data, archive.size, expected)
            pair.append(data)
        caches.append(Prefix(archive.size, pair))
    return caches


def forward(net, cache, x):
    """Keep only the current layer and one in-flight expansion live."""
    h = net.embed_tokens(x)
    prev = None
    for layer, c in zip(net.layers, cache, strict=True):
        h = layer(h, mask="causal" if x.shape[1] > 1 else None, cache=c)
        mx.async_eval(h)
        if prev is not None:
            mx.eval(prev)
        prev = h
    return net.embed_tokens.as_linear(net.norm(h[:, -1:]))
