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
    """Optional BGE-small encoder using MLX, only when explicitly requested.

    NOT used by default because on a shared laptop the GPU may be busy with a
    long experiment.  Importing this class does not import MLX.
    """

    name = "bge-small-en-v1.5"
    dim = 384

    def __init__(self, path):
        self.path = Path(path).expanduser()
        if not (self.path / "model.safetensors").exists():
            raise FileNotFoundError(f"Missing BGE-small model at {self.path}")
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        import sys

        # Reuse the proven BGE-small wrapper from the main repository if it is
        # available; otherwise explain how to point at it.
        for candidate in (Path(__file__).resolve().parent.parent / "experiments"):
            if (candidate / "semantic.py").exists():
                sys.path.insert(0, str(candidate))
                break
        try:
            from semantic import PassageModel  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "BGE embeddings need MLX plus experiments/semantic.py; "
                "use --embedder hash or install the main repo environment."
            ) from exc
        self._model = PassageModel(self.path)
        self.dim = 384
        return self._model

    def embed_one(self, text):
        return np.asarray(self._load()([text])[0], dtype=np.float32)

    def embed_many(self, texts, batch_size=32):
        model = self._load()
        rows = []
        for i in range(0, len(texts), batch_size):
            rows.append(np.asarray(model(texts[i : i + batch_size]), dtype=np.float32))
        return np.concatenate(rows, axis=0) if rows else np.zeros((0, 384), dtype=np.float32)


def make_embedder(kind="hash", model_path=None):
    if kind in ("hash", "hashing", "hash384"):
        return HashingEmbedder()
    if kind in ("bge", "bge-small", "mlx"):
        path = model_path or "~/models/compress_kv/dense"
        return BgeEmbedder(path)
    raise ValueError(f"Unknown embedder: {kind}")
