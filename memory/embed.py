"""Dependency-light dense embeddings for small on-device memory stores.

The default ``HashingEmbedder`` projects word, bigram and character n-gram
features into a fixed 384-dimensional vector with signed feature hashing.  It
is deterministic, CPU-only, needs no model download, and is fast enough to
index hundreds of thousands of messages on a laptop.  The interface is kept
small so a stronger local encoder (for example BGE-small via MLX on a quiet
machine) can be plugged in later.

For a multi-month development-log history the hashing encoder mainly complements BM25
and trigram search; it is not a replacement for a trained retriever.  The
docs state this limitation explicitly.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOKEN = re.compile(r"[A-Za-z0-9_]+")
STOP = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "his", "how", "i", "if", "in", "into", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "she", "so", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "to", "was", "we",
    "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "would", "you", "your",
}


def content_tokens(text):
    return [t for t in (m.group(0).lower() for m in TOKEN.finditer(text)) if t not in STOP]


@dataclass
class HashingEmbedder:
    dim: int = 384
    name: str = "hash384-v1"

    def _features(self, text):
        words = [m.group(0).lower() for m in TOKEN.finditer(text)]
        feats = {}
        for w in words:
            feats["w:" + w] = feats.get("w:" + w, 0.0) + 1.0
        for a, b in zip(words, words[1:]):
            key = "b:" + a + " " + b
            feats[key] = feats.get(key, 0.0) + 0.65
        for w in words:
            if len(w) >= 4:
                padded = "^" + w + "$"
                for n in (3, 4, 5):
                    for i in range(0, len(padded) - n + 1):
                        key = "c:" + padded[i : i + n]
                        feats[key] = feats.get(key, 0.0) + 0.25
        return feats

    def embed_one(self, text):
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat, weight in self._features(text).items():
            h = zlib.crc32(feat.encode("utf-8")) ^ zlib.crc32(self.name.encode("utf-8"))
            idx = h % self.dim
            sign = 1.0 if (h >> 16) & 1 else -1.0
            vec[idx] += sign * (1.0 + np.log1p(weight))
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_many(self, texts, batch_size=512):
        rows = [self.embed_one(t) for t in texts]
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack(rows).astype(np.float32)


class BgeEmbedder:
    """BGE-small-en-v1.5 encoder on CPU using MLX.

    The model directory must contain ``config.json``, ``model.safetensors`` and
    ``tokenizer.json`` (for example a local BAAI/bge-small-en-v1.5 checkpoint).
    MLX is explicitly pinned to the CPU device so indexing never competes with
    a GPU job running elsewhere on the machine.  Importing this class does not
    import MLX.
    """

    name = "bge-small-en-v1.5"
    dim = 384
    query_prefix = "Represent this sentence for searching relevant passages: "

    def __init__(self, path=None):
        import os

        path = path or os.environ.get("MEMORY_BGE_MODEL") or "~/models/compress_kv/dense"
        self.path = Path(path).expanduser()
        if not (self.path / "model.safetensors").exists():
            raise FileNotFoundError(f"Missing BGE-small model at {self.path}")
        self._weights = None
        self._tok = None

    def _load(self):
        if self._weights is not None:
            return self._weights, self._tok
        import mlx.core as mx
        from tokenizers import Tokenizer

        mx.set_default_device(mx.cpu)
        tok = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        tok.enable_padding()
        tok.enable_truncation(max_length=512)
        raw = mx.load(str(self.path / "model.safetensors"))
        weights = {k.removeprefix("bert."): v.astype(mx.float16) for k, v in raw.items()}
        mx.eval(weights)
        self._weights, self._tok = weights, tok
        return weights, tok

    def _forward(self, texts):
        import mlx.core as mx
        from mlx import nn

        w, tok = self._load()
        batch = tok.encode_batch(texts)
        ids = mx.array([b.ids for b in batch])
        segments = mx.array([b.type_ids for b in batch])
        n, length = ids.shape
        if length > 512:
            raise ValueError("Split passages longer than 512 BGE tokens")
        mask = (ids != 0)[:, None, None, :]

        def project(x, key):
            return mx.addmm(w[key + ".bias"], x, w[key + ".weight"].T)

        def norm(x, key):
            return mx.fast.layer_norm(x, w[key + ".weight"], w[key + ".bias"], 1e-12)

        x = norm(
            w["embeddings.word_embeddings.weight"][ids]
            + w["embeddings.position_embeddings.weight"][:length]
            + w["embeddings.token_type_embeddings.weight"][segments],
            "embeddings.LayerNorm",
        )
        for depth in range(12):
            prefix = f"encoder.layer.{depth}."
            q, k, v = [
                project(x, prefix + "attention.self." + key)
                .reshape(n, length, 12, 32)
                .transpose(0, 2, 1, 3)
                for key in ("query", "key", "value")
            ]
            z = mx.fast.scaled_dot_product_attention(q, k, v, scale=32**-0.5, mask=mask)
            z = z.transpose(0, 2, 1, 3).reshape(n, length, 384)
            x = norm(
                x + project(z, prefix + "attention.output.dense"),
                prefix + "attention.output.LayerNorm",
            )
            z = nn.gelu(project(x, prefix + "intermediate.dense"))
            x = norm(
                x + project(z, prefix + "output.dense"),
                prefix + "output.LayerNorm",
            )
        pooled = x[:, 0].astype(mx.float32)
        normed = pooled / mx.linalg.norm(pooled, axis=1, keepdims=True)
        return np.asarray(normed, dtype=np.float32)

    def embed_one(self, text):
        import numpy as np

        return self._forward([self.query_prefix + text])[0]

    def embed_many(self, texts, batch_size=16):
        rows = []
        for i in range(0, len(texts), batch_size):
            rows.append(self._forward(texts[i : i + batch_size]))
        return np.concatenate(rows, axis=0) if rows else np.zeros((0, 384), dtype=np.float32)


def make_embedder(kind="hash", model_path=None):
    if kind in ("hash", "hashing", "hash384"):
        return HashingEmbedder()
    if kind in ("bge", "bge-small", "mlx"):
        return BgeEmbedder(model_path)
    raise ValueError(f"Unknown embedder: {kind}")
