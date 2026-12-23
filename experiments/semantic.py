"""Query-independent vector and word index over ranges of a sealed token tape."""

import itertools
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from math import log

import mlx.core as mx
import numpy as np
from mlx import nn
from tokenizers import Tokenizer


class PassageModel:
    """Frozen BGE-small embeddings or MS MARCO MiniLM-L6 pair scores in MLX."""

    def __init__(self, path, *, rerank=False):
        self.rerank = rerank
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tok.enable_padding()
        self.w = {
            k.removeprefix("bert."): v.astype(mx.float16)
            for k, v in mx.load(str(path / "model.safetensors")).items()
        }
        mx.eval(self.w)

    def __call__(self, texts):
        batch = self.tok.encode_batch(texts)
        ids = mx.array([b.ids for b in batch])
        segments = mx.array([b.type_ids for b in batch])
        n, length = ids.shape
        if length > 512:
            raise ValueError("Split passages longer than 512 BGE tokens")
        mask = (ids != 0)[:, None, None, :]
        w = self.w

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
        for depth in range(6 if self.rerank else 12):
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
                x + project(z, prefix + "output.dense"), prefix + "output.LayerNorm"
            )
        if self.rerank:
            pooled = mx.tanh(project(x[:, 0], "pooler.dense"))
            return np.asarray(project(pooled, "classifier")[:, 0].astype(mx.float32))
        x = x[:, 0].astype(mx.float32)
        return np.asarray(x / mx.linalg.norm(x, axis=1, keepdims=True))

    def query(self, question):
        return self(
            ["Represent this sentence for searching relevant passages: " + question]
        )[0]


def words(text):
    return re.findall(r"[A-Za-z]+", text)


def encode_index(tape, documents, encoder):
    """Store 384 signed bytes per vector, lexical postings and offsets. No queries."""
    terms = defaultdict(list)
    mentions = defaultdict(list)
    spans, vectors, pending = [], [], []

    def flush():
        matrix = encoder(pending)
        scale = np.abs(matrix).max(axis=1, keepdims=True)
        if not np.isfinite(scale).all() or (scale == 0).any():
            raise ValueError("Invalid embedding")
        vectors.append(np.rint(matrix * (127 / scale)).astype("i1").tobytes())
        pending.clear()

    for i, (start, stop, text) in enumerate(documents):
        if not 0 <= start < stop <= tape.size or (i and start <= spans[-1][0]):
            raise ValueError("Expected ordered token ranges")
        spans.append((start, stop))
        tokens = words(text)
        for term, freq in Counter(t.lower() for t in tokens).items():
            terms[term].append((i, freq))
        # A subject can lead into another fact. A name that only occurs as
        # the final value in two unrelated records is weak evidence of a link.
        for name in sorted({t for t in tokens[:-1] if t.istitle()}):
            mentions[name].append(i)
        pending.append(text)
        if len(pending) == 32:
            flush()
    if not spans:
        raise ValueError("No passages to index")
    if pending:
        flush()
    links = [ids for ids in mentions.values() if 2 <= len(ids) <= 8]
    header = {
        "format": "BGE1",
        "tape": sha256(tape.data).hexdigest(),
        "spans": spans,
        "terms": terms,
        "links": links,
    }
    payload = (
        json.dumps(header, separators=(",", ":")).encode() + b"\n" + b"".join(vectors)
    )
    return sha256(payload).digest() + payload


class PassageIndex:
    def __init__(self, tape, blob):
        if sha256(blob[32:]).digest() != blob[:32]:
            raise ValueError("Corrupt index")
        header, raw = blob[32:].split(b"\n", 1)
        data = json.loads(header)
        if data["format"] != "BGE1" or data["tape"] != sha256(tape.data).hexdigest():
            raise ValueError("Index does not match this tape")
        self.spans = [tuple(pair) for pair in data["spans"]]
        n = len(self.spans)
        if not n or any(not 0 <= a < b <= tape.size for a, b in self.spans):
            raise ValueError("Bad token range")
        self.terms = data["terms"]
        lengths = np.zeros(n)
        for posting in self.terms.values():
            for i, count in posting:
                lengths[i] += count
        self.norm = 1.2 * (0.25 + 0.75 * lengths / max(lengths.mean(), 1))
        self.related = [set() for _ in self.spans]
        for posting in self.terms.values():
            if 2 <= len(posting) <= 8:
                for i, _ in posting:
                    self.related[i].update(j for j, _ in posting)
        self.links = [set() for _ in self.spans]
        for group in data["links"]:
            for i in group:
                self.links[i].update(group)
        x = np.frombuffer(raw, dtype="i1").reshape(n, 384).astype(np.float32)
        self.matrix = x / np.linalg.norm(x, axis=1, keepdims=True)

    def bm25(self, question):
        n = len(self.spans)
        scores = np.zeros(n)
        for term in dict.fromkeys(words(question.lower())):
            posting = self.terms.get(term, ())
            idf = log((n + 1) / (len(posting) + 0.5))
            for i, tf in posting:
                scores[i] += idf * tf * 2.2 / (tf + self.norm[i])
        return scores

    def rank(self, question, query_vector, k=10):
        """Same k for each method. Expand strong matches through rare names and words."""
        lexical = self.bm25(question)
        dense = self.matrix @ query_vector
        # Weak lexical matches (often stopwords) should not dominate semantics.
        hybrid = dense + 0.12 * lexical / max(lexical.max(), 10)
        # Keep three independent candidates even when a mention links many records.
        anchors = np.argsort(-hybrid, kind="stable")[: min(3, k)]
        combined = hybrid.copy()
        for i in anchors:
            for j in self.related[i]:
                combined[j] = max(combined[j], hybrid[j] + 0.04)
            for j in self.links[i]:
                if i != j:
                    combined[j] = max(combined[j], hybrid[j] + 0.16)
        combined[anchors] = hybrid[anchors] + 1

        def top(scores):
            return [self.spans[i] for i in np.argsort(-scores, kind="stable")[:k]]

        return {
            "bm25": top(lexical),
            "dense": top(dense),
            "hybrid": top(hybrid),
            "linked": top(combined),
        }


def read_passages(tok, tape, spans):
    """Use source bytes again at answer time, ordered by token position."""
    return [
        tok.decode(tape.read(a, b).tolist(), skip_special_tokens=False)
        for a, b in sorted(spans)
    ]


def comments(tok, tape):
    """Find Python comment candidates on the tape without any journal marker.

    Recognize single '#' tokens, including those with a leading space. The
    Qwen byte-BPE vocabulary uses Ġ for space and Ċ for linefeed. This is a
    lexical scan, so a '#' in a string can be a false positive.
    """
    from cone import PAGE, VOCAB

    hashes = np.zeros(VOCAB, dtype=bool)
    ends = np.zeros(VOCAB, dtype=bool)
    for piece, i in tok.get_vocab().items():
        hashes[i] = piece.lstrip("Ġ") == "#"
        ends[i] = "Ċ" in piece
    space = tok.token_to_id("Ġ")
    max_length = 96
    for base in range(0, tape.size, PAGE):
        ids = tape.read(base, min(tape.size, base + PAGE + max_length + 2))
        eol = ends[ids]
        for j in np.flatnonzero(hashes[ids[:PAGE]]):
            start = int(j) + 1
            if start < len(ids) and ids[start] == space:
                start += 1
            line_break = np.flatnonzero(eol[start : start + max_length])
            if not len(line_break):
                continue
            stop = start + int(line_break[0])
            if tok.id_to_token(int(ids[stop])).strip("Ċ"):
                stop += 1
            text = tok.decode(ids[start:stop].tolist(), skip_special_tokens=False)
            if len(words(text)) >= 4:
                yield base + start, base + stop, text


def focus(question, ranked, passages, reranker):
    """Select a connected set of notes for the reader, using no gold metadata.

    Group repeated clauses with an optional date prefix and a changing final
    value. Otherwise prefer a shared multiword name in the strongest match.
    If no group or name links match, rerank the individual passages.
    This heuristic is intended for short, chronological English event logs.
    """
    lines = dict(zip(sorted(ranked), passages, strict=True))
    groups = defaultdict(list)
    terms = set(words(question.lower()))
    for span, line in lines.items():
        clause = re.sub(r"^[^,]{1,20},\s+", "", line.strip())
        key = tuple(words(clause.lower())[:-1])
        if len(key) >= 4 and len(terms.intersection(key)) >= 3:
            groups[key].append(span)
    candidates = [
        g for g in groups.values() if len(g) >= 2 and set(g).intersection(ranked[:3])
    ]
    if candidates:
        chosen = min(
            candidates,
            key=lambda group: sum(ranked.index(s) for s in group) / len(group),
        )
        tags = ["earlier"] * (len(chosen) - 2) + ["immediately previous", "latest"]
        return chosen, [
            f"[{tag}] {lines[s]}" for s, tag in zip(chosen, tags, strict=True)
        ]

    def names(span):
        ws = words(lines[span])
        return {
            (a, b) for a, b in itertools.pairwise(ws) if a.istitle() and b.istitle()
        }

    anchor = names(ranked[0])
    neighbors = [s for s in ranked if anchor.intersection(names(s))]
    if len(neighbors) > 1 and terms.intersection(words(lines[ranked[0]].lower())):
        chosen = sorted(neighbors)
        return chosen, [lines[s] for s in chosen]
    scores = reranker([(question, lines[s]) for s in ranked])
    best = ranked[int(np.argmax(scores))]
    return [best], [lines[best]]
