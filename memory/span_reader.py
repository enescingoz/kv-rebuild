"""Local extractive span reader (MiniLM SQuAD2) on CPU, optional dependency.

This mirrors the proven span-reader kernel used elsewhere in KV Rebuild:
frozen deepset/minilm-uncased-squad2, FP32 weights, CPU MLX stream.  The caller
supplies only authorized evidence text; the reader returns a contiguous span of
that text plus a confidence margin, never free-form text.

Model directory (config.json, model.safetensors, vocab.txt) is configurable
through MEMORY_SPAN_MODEL; default ~/models/compress_kv/reader.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_SPAN = 30


@dataclass(frozen=True)
class Span:
    record: int
    start: int
    end: int
    margin: float


class SpanReader:
    def __init__(self, path=None):
        path = Path(path or os.environ.get("MEMORY_SPAN_MODEL") or "~/models/compress_kv/reader").expanduser()
        self.path = path
        if not (path / "model.safetensors").exists():
            raise FileNotFoundError(f"Missing span reader model at {path}")
        from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if config.get("architectures") != ["BertForQuestionAnswering"]:
            raise ValueError("Expected a BERT question-answering checkpoint")
        self.tok = Tokenizer(models.WordPiece.from_file(str(path / "vocab.txt"), unk_token="[UNK]"))
        self.tok.normalizer = normalizers.BertNormalizer(lowercase=True)
        self.tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        self.tok.post_processor = processors.BertProcessing(("[SEP]", 102), ("[CLS]", 101))
        self.tok.enable_truncation(max_length=512, stride=MAX_SPAN + 2, strategy="only_second")
        self._w = None

    def _load(self):
        if self._w is not None:
            return self._w
        import mlx.core as mx

        with mx.stream(mx.cpu):
            raw = mx.load(str(self.path / "model.safetensors"))
            self._w = {k.removeprefix("bert."): v for k, v in raw.items()}
            mx.eval(self._w)
        return self._w

    def logits(self, batch):
        import mlx.core as mx
        from mlx import nn

        w = self._load()
        n = len(batch)
        length = max(len(b.ids) for b in batch)
        if length > 512:
            raise ValueError("Oversized input")

        def padded(field):
            return mx.array([getattr(b, field) + [0] * (length - len(b.ids)) for b in batch])

        def project(x, key):
            return mx.addmm(w[key + ".bias"], x, w[key + ".weight"].T)

        def norm(x, key):
            return mx.fast.layer_norm(x, w[key + ".weight"], w[key + ".bias"], 1e-12)

        with mx.stream(mx.cpu):
            ids = padded("ids")
            types = padded("type_ids")
            mask = (ids != 0)[:, None, None, :]
            x = norm(
                w["embeddings.word_embeddings.weight"][ids]
                + w["embeddings.position_embeddings.weight"][:length]
                + w["embeddings.token_type_embeddings.weight"][types],
                "embeddings.LayerNorm",
            )
            for i in range(12):
                p = f"encoder.layer.{i}."
                q, k, v = [
                    project(x, p + "attention.self." + name)
                    .reshape(n, length, 12, 32)
                    .transpose(0, 2, 1, 3)
                    for name in ("query", "key", "value")
                ]
                z = mx.fast.scaled_dot_product_attention(q, k, v, scale=32**-0.5, mask=mask)
                x = norm(
                    x + project(z.transpose(0, 2, 1, 3).reshape(x.shape),
                                p + "attention.output.dense"),
                    p + "attention.output.LayerNorm",
                )
                z = nn.gelu(project(x, p + "intermediate.dense"))
                x = norm(x + project(z, p + "output.dense"), p + "output.LayerNorm")
            return np.asarray(project(x, "qa_outputs"))

    def spans(self, question, texts):
        import numpy as np
        from tokenizers import Encoding  # noqa: F401

        if not texts:
            return []
        if not question.strip() or len(self.tok.encode(question, add_special_tokens=False).ids) > 256:
            raise ValueError("Use a nonempty question up to 256 WordPieces")
        jobs = []
        for j, text in enumerate(texts):
            enc = self.tok.encode(question, text)
            jobs.extend((j, b) for b in [enc, *enc.overflowing])
        jobs.sort(key=lambda job: len(job[1].ids))
        best = {}
        while jobs:
            size = min(len(jobs), max(1, 1024 // len(jobs[-1][1].ids)), 12)
            section = jobs[-size:]
            del jobs[-size:]
            outs = self.logits([e for _, e in section])
            for (j, enc), out in zip(section, outs, strict=True):
                hit = self._extract(j, enc, out[: len(enc.ids)])
                if hit and (j not in best or hit.margin > best[j].margin):
                    best[j] = hit
        return sorted(best.values(), key=lambda x: (-x.margin, x.record))

    @staticmethod
    def _extract(i, encoded, logits):
        import numpy as np

        offsets = encoded.offsets
        sequence = encoded.sequence_ids
        tokens = encoded.tokens
        parts = [j for j, s in enumerate(sequence) if s == 1 and offsets[j][1] > offsets[j][0]]
        if not parts:
            return None
        if len(parts) != parts[-1] - parts[0] + 1 or logits.shape != (len(sequence), 2) or not np.isfinite(logits).all():
            raise ValueError("Unexpected token alignment or invalid scores")
        starts = np.asarray(parts)
        ends = starts[:, None] + np.arange(MAX_SPAN)
        valid = ends <= starts[-1]
        ends = ends.clip(max=starts[-1])
        cont = np.array([w.startswith("##") for w in tokens] + [False])
        valid &= ~cont[starts, None] & ~cont[ends + 1]
        if not valid.any():
            return None
        scores = logits[starts, 0, None] + logits[ends, 1]
        scores[~valid] = -np.inf
        k, l = np.unravel_index(np.argmax(scores), scores.shape)
        a, b = offsets[starts[k]][0], offsets[ends[k, l]][1]
        if not 0 <= a < b:
            raise ValueError("Empty answer span")
        return Span(i, int(a), int(b), float(scores[k, l] - logits[0].sum()))
