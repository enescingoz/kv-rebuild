"""Read exact character spans from independent question / message pairs on CPU."""

import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from contrast_memory_eval import digest

WEIGHTS = "240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6"
VOCAB = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
MAX_SPAN = 30


@dataclass(frozen=True)
class Span:
    record: int
    start: int
    end: int
    margin: float


def tokenizer(path):
    if digest(path) != VOCAB:
        raise ValueError("Expected uncased MiniLM vocabulary")
    t = Tokenizer(models.WordPiece.from_file(str(path), unk_token="[UNK]"))
    t.normalizer = normalizers.BertNormalizer(lowercase=True)
    t.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    t.post_processor = processors.BertProcessing(("[SEP]", 102), ("[CLS]", 101))
    t.enable_truncation(max_length=512, stride=MAX_SPAN + 2, strategy="only_second")
    return t


def extract(i, encoded, logits):
    """Use only complete words from the second sequence, never prompt or padding."""
    offsets = encoded.offsets
    sequence = encoded.sequence_ids
    tokens = encoded.tokens
    parts = [
        j for j, s in enumerate(sequence) if s == 1 and offsets[j][1] > offsets[j][0]
    ]
    if not parts:
        return None
    if (
        len(parts) != parts[-1] - parts[0] + 1
        or logits.shape != (len(sequence), 2)
        or not np.isfinite(logits).all()
    ):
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
    return Span(i, a, b, float(scores[k, l] - logits[0].sum()))


class SpanReader:
    """Frozen deepset/minilm-uncased-squad2, FP32. The caller owns authorization."""

    def __init__(self, path):
        path = Path(path)
        config = json.loads((path / "config.json").read_bytes())
        if (
            config["architectures"] != ["BertForQuestionAnswering"]
            or config["num_hidden_layers"] != 12
            or config["num_attention_heads"] != 12
            or config["hidden_size"] != 384
            or config["layer_norm_eps"] != 1e-12
            or digest(path / "model.safetensors") != WEIGHTS
        ):
            raise ValueError("Unexpected span model")
        self.tok = tokenizer(path / "vocab.txt")
        with mx.stream(mx.cpu):
            self.w = {
                k.removeprefix("bert."): v
                for k, v in mx.load(str(path / "model.safetensors")).items()
            }
            mx.eval(self.w)

    def logits(self, batch):
        w = self.w
        n = len(batch)
        length = max(len(b.ids) for b in batch)
        if length > 512:
            raise ValueError("Oversized input")

        def padded(field):
            return mx.array(
                [getattr(b, field) + [0] * (length - len(b.ids)) for b in batch]
            )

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
                z = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=32**-0.5, mask=mask
                )
                x = norm(
                    x
                    + project(
                        z.transpose(0, 2, 1, 3).reshape(x.shape),
                        p + "attention.output.dense",
                    ),
                    p + "attention.output.LayerNorm",
                )
                z = nn.gelu(project(x, p + "intermediate.dense"))
                x = norm(x + project(z, p + "output.dense"), p + "output.LayerNorm")
            return np.asarray(project(x, "qa_outputs"))

    def spans(self, question, texts):
        if not texts:
            return []
        if (
            not question.strip()
            or len(self.tok.encode(question, add_special_tokens=False).ids) > 256
        ):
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
                hit = extract(j, enc, out[: len(enc.ids)])
                if hit and (j not in best or hit.margin > best[j].margin):
                    best[j] = hit
        return sorted(best.values(), key=lambda x: (-x.margin, x.record))
