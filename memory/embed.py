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

    def __init__(self, path=None, max_tokens=None, dtype=None):
        import os

        path = path or os.environ.get("MEMORY_BGE_MODEL") or "~/models/compress_kv/dense"
        self.path = Path(path).expanduser()
        if not (self.path / "model.safetensors").exists():
            raise FileNotFoundError(f"Missing BGE-small model at {self.path}")
        self.max_tokens = int(max_tokens or os.environ.get("MEMORY_BGE_MAX_TOKENS", "512"))
        self.dtype = dtype or os.environ.get("MEMORY_BGE_DTYPE", "float32")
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
        tok.enable_truncation(max_length=self.max_tokens)
        raw = mx.load(str(self.path / "model.safetensors"))
        target = mx.float32 if self.dtype in ("float32", "f32") else mx.float16
        weights = {k.removeprefix("bert."): v.astype(target) for k, v in raw.items()}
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
        if length > self.max_tokens:
            raise ValueError(f"Split passages longer than {self.max_tokens} BGE tokens")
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


class OnnxBgeEmbedder:
    """BGE-small-en-v1.5 ONNX (CPU, multi-threaded) for fast large-history indexing.

    Model directory contains ``model.onnx`` or ``model_quantized.onnx`` plus
    ``tokenizer.json``.  Defaults are chosen for laptop-friendly indexing:
    128-token truncation and 4 CPU threads.  The query instruction prefix is
    identical to BgeEmbedder.
    """

    name = "bge-small-en-v1.5-onnx"
    dim = 384
    query_prefix = "Represent this sentence for searching relevant passages: "

    def __init__(self, path=None, model_file=None, max_tokens=None, threads=None):
        import os

        path = path or os.environ.get("MEMORY_BGE_ONNX_DIR") or "~/models/compress_kv/bge_onnx"
        self.path = Path(path).expanduser()
        if model_file:
            mf = self.path / model_file
        else:
            q = self.path / "model_quantized.onnx"
            mf = q if q.exists() else self.path / "model.onnx"
        if not mf.exists():
            raise FileNotFoundError(f"Missing ONNX BGE model at {mf}")
        self.model_file = mf
        tok = self.path / "tokenizer.json"
        if not tok.exists():
            tok = Path("~/models/compress_kv/dense/tokenizer.json").expanduser()
        if not tok.exists():
            raise FileNotFoundError("Missing BGE tokenizer.json")
        self.tok_path = tok
        self.max_tokens = int(max_tokens or os.environ.get("MEMORY_BGE_MAX_TOKENS", "128"))
        self.threads = int(threads or os.environ.get("MEMORY_BGE_THREADS", str(min(4, os.cpu_count() or 1))))
        self._sess = None
        self._tok = None

    def _load(self):
        if self._sess is not None:
            return self._sess, self._tok
        import onnxruntime as ort
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(self.tok_path))
        tok.enable_truncation(max_length=self.max_tokens)
        tok.enable_padding(pad_id=0, pad_token="[PAD]")
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(str(self.model_file), sess_options=so,
                                           providers=["CPUExecutionProvider"])
        self._tok = tok
        return self._sess, tok

    def _forward(self, texts, batch_size=64):
        import numpy as np

        sess, tok = self._load()
        input_names = {i.name for i in sess.get_inputs()}
        outputs = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            order = sorted(range(len(chunk)), key=lambda i: len(chunk[i]))
            encs = tok.encode_batch([chunk[i] for i in order])
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            types = np.array([e.type_ids for e in encs], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = types
            out = sess.run(None, feeds)[0][:, 0, :].astype(np.float32)
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.maximum(norms, 1e-12)
            restored = np.zeros_like(out)
            for j, i in enumerate(order):
                restored[i] = out[j]
            outputs.append(restored)
        return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 384), dtype=np.float32)

    def embed_one(self, text):
        return self._forward([self.query_prefix + text])[0]

    def embed_many(self, texts, batch_size=64):
        return self._forward(texts, batch_size=batch_size)


def make_embedder(kind="hash", model_path=None):
    if kind in ("hash", "hashing", "hash384"):
        return HashingEmbedder()
    if kind in ("bge", "bge-small", "mlx"):
        return BgeEmbedder(model_path)
    if kind in ("bge-onnx", "onnx"):
        return OnnxBgeEmbedder(model_path)
    raise ValueError(f"Unknown embedder: {kind}")
