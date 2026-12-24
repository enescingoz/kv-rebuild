"""Field isolation and a separate FP64 check of the span reader."""

import math
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from span_reader import Span, SpanReader, extract
from span_trial import decide


class ExtractTests(unittest.TestCase):
    def test_offsets_are_complete_words_from_the_second_input(self):
        enc = SimpleNamespace(
            sequence_ids=[None, 0, None, 1, 1, 1, None],
            tokens=["[CLS]", "what", "[SEP]", "sun", "##ny", "days", "[SEP]"],
            offsets=[(0, 0), (0, 4), (0, 0), (0, 3), (3, 5), (6, 10), (0, 0)],
        )
        logits = np.array(
            [[1, 2], [500, 500], [1000, 1000], [3, 400], [300, 4], [2, 0], [200, 200]],
            dtype=np.float32,
        )
        self.assertEqual(extract(4, enc, logits), Span(4, 0, 5, 4))
        logits[0, 1] = np.nan
        with self.assertRaises(ValueError):
            extract(4, enc, logits)

    def test_agreement_requires_distinct_turns(self):
        records = [{"session": 0, "turn": 0, "text": "blue"} for _ in range(2)]
        hits = [Span(0, 0, 4, 7), Span(1, 0, 4, 3)]

        def select():
            return decide(records, [0, 1], hits, "agreement")

        self.assertEqual(select()["status"], "unknown")
        records[1]["turn"] = 1
        self.assertEqual(select()["indices"], [0, 1])
        records[1]["text"] = "pink"
        self.assertEqual(select()["status"], "unknown")
        hits[1] = Span(-1, 0, 4, 5)
        with self.assertRaises(ValueError):
            select()

    def test_only_positive_scores(self):
        records = [{"text": "cyan"}]
        self.assertEqual(
            decide(records, [0], [Span(0, 0, 4, 0)], "five")["status"], "unknown"
        )
        self.assertEqual(
            decide(records, [0], [Span(0, 0, 4, 2)], "five")["text"], "cyan"
        )


def reference(weights, enc):
    """No padding or MLX attention operations. Evaluate each head separately."""

    def tensor(k):
        return np.asarray(weights[k], dtype=np.float64)

    def layer(x, k):
        return x @ tensor(k + ".weight").T + tensor(k + ".bias")

    def norm(x, k):
        z = x - x.mean(axis=1, keepdims=True)
        return z / np.sqrt(np.mean(z * z, axis=1, keepdims=True) + 1e-12) * tensor(
            k + ".weight"
        ) + tensor(k + ".bias")

    x = norm(
        np.asarray(weights["embeddings.word_embeddings.weight"])[enc.ids].astype(
            np.float64
        )
        + tensor("embeddings.token_type_embeddings.weight")[enc.type_ids]
        + tensor("embeddings.position_embeddings.weight")[: len(enc.ids)],
        "embeddings.LayerNorm",
    )
    for d in range(12):
        p = f"encoder.layer.{d}."
        q, k, v = [
            np.split(layer(x, p + "attention.self." + name), 12, axis=1)
            for name in ("query", "key", "value")
        ]
        pieces = []
        for a, b, c in zip(q, k, v, strict=True):
            z = a @ b.T / math.sqrt(32)
            attn = np.exp(z - z.max(1, keepdims=True))
            pieces.append((attn / attn.sum(1, keepdims=True)) @ c)
        x = norm(
            x + layer(np.hstack(pieces), p + "attention.output.dense"),
            p + "attention.output.LayerNorm",
        )
        y = layer(x, p + "intermediate.dense")
        y = 0.5 * y * (1 + np.vectorize(math.erf)(y / math.sqrt(2)))
        x = norm(x + layer(y, p + "output.dense"), p + "output.LayerNorm")
    return layer(x, "qa_outputs")


@unittest.skipUnless(
    os.getenv("SPAN_MODEL"), "set SPAN_MODEL for the optional local FP64 control"
)
class NumericalTests(unittest.TestCase):
    def test_padding_and_independent_reference(self):
        model = SpanReader(Path(os.environ["SPAN_MODEL"]))
        q = "Where is the kite?"
        texts = [
            "The kite is behind the shed.",
            "The wind was strong that morning and I didn't find my kite.",
        ]
        batch = [model.tok.encode(q, t) for t in texts]
        full = model.logits(batch)
        for i, b in enumerate(batch):
            control = reference(model.w, b)
            observed = full[i, : len(b.ids)]
            np.testing.assert_allclose(observed, control, rtol=0, atol=2e-4)
            np.testing.assert_allclose(model.logits([b])[0], control, rtol=0, atol=2e-4)
            self.assertEqual(
                extract(i, b, control).start, extract(i, b, observed).start
            )
            self.assertEqual(extract(i, b, control).end, extract(i, b, observed).end)
