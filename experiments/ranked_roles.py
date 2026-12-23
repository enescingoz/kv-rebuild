"""Second-pass matching of reworded responsibilities in the event reader."""

import re

import mlx.core as mx
import numpy as np

from event_memory import _PREVIOUS, _ROLES, EventMemory, Reply, _key, _missing

# Qwen3-Reranker yes/no prompt format, adapted for a pair of short descriptions.
_SYSTEM = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    'the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
_PREFIX = _SYSTEM + (
    "<Instruct>: Given a description of an activity or service, find the short name "
    "that means the same thing.\n<Query>: "
)
_DEFINITION = _SYSTEM + (
    "<Instruct>: Given the name of an activity or service, find a precise definition of it.\n<Query>: "
)
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class TopicRanker:
    def __init__(self, path):
        from mlx_lm import load

        model, self.tok = load(str(path))
        if not model.args.tie_word_embeddings:
            raise ValueError("Expected tied embedding weights")
        self.net = model.model
        yes, no = [
            self.tok.encode(word, add_special_tokens=False) for word in ("yes", "no")
        ]
        if len(yes) != 1 or len(no) != 1 or yes == no:
            raise ValueError("Expected single, distinct yes and no tokens")
        self.labels = mx.array([yes[0], no[0]])

    def __call__(self, query, topics):
        prompts = [
            _PREFIX + query + "\n<Document>: " + topic + _SUFFIX for topic in topics
        ]
        return self._scores(prompts)

    def bidirectional(self, query, topics):
        """Score the short name as a match and the description as its definition."""
        reverse = [
            _DEFINITION + topic + "\n<Document>: " + query + _SUFFIX for topic in topics
        ]
        return self(query, topics) + self._scores(reverse)

    def _scores(self, prompts):
        rows = [self.tok.encode(text, add_special_tokens=False) for text in prompts]
        length = max(map(len, rows))
        # Causal masking keeps right padding out of each real final position.
        ids = mx.array([row + [0] * (length - len(row)) for row in rows])
        last = mx.array([len(row) - 1 for row in rows])
        vectors = self.net(ids)[mx.arange(len(rows)), last]
        logits = vectors @ self.net.embed_tokens.weight[self.labels].T
        return np.asarray(
            logits[:, 0].astype(mx.float32) - logits[:, 1].astype(mx.float32)
        )


def responsibility(question):
    """Separate the role from the description before interpreting time or place."""
    q = question.strip().casefold()
    if not q.startswith("who ") or re.search(r"\b(?:not|never|except)\b", q):
        return None
    hits = [
        (m.start(), -m.end(), r)
        for r in ("deputy", "lead", "contact")
        if (m := _ROLES[r].search(q))
    ]
    if not hits:
        return None
    _, negative_end, role = min(hits)
    end = -negative_end
    if role == "contact" or _PREVIOUS.search(q[:end]):
        return None
    phrase = re.sub(
        r"^(?:(?:of|for|on|the|in|with|over)\s+)+", "", q[end:].strip(" ?.")
    )
    if not phrase or len(phrase) > 300 or not re.fullmatch(r"[\w ,'/–-]+", phrase):
        return None
    return role, phrase


class RankedRoles:
    """Rerank candidate subjects only. Reuse the exact evidence reader for values."""

    def __init__(self, reader: EventMemory, ranker):
        self.reader = reader
        self.ranker = ranker

    def ask(self, question):
        role_info = responsibility(question)
        if not role_info:
            return self.reader.ask(question)
        role, phrase = role_info
        reader = self.reader
        # Preserve exact lookups including missing roles. Never substitute a
        # different subject when the requested one already exists in the index.
        exact = _key(question, role)
        if exact in reader.postings:
            return reader.ask(question)
        ids = [i for i, s in enumerate(reader.subjects) if role in reader.postings[s]]
        if not ids:
            return _missing("no candidates")
        query = reader.encoder([phrase])[0]
        norm = np.linalg.norm(query)
        if not np.isfinite(norm) or not norm:
            raise ValueError("Invalid query embedding")
        cosine = reader.vectors[ids] @ (query / norm)
        top = np.argsort(-cosine, kind="stable")[:8]
        if cosine[top[0]] < 0.65:
            return _missing("uncertain subject", float(cosine[top[0]]))
        choices = [reader.subjects[ids[i]] for i in top]
        logits = self.ranker(phrase, choices)
        if logits.shape != (len(choices),) or not np.isfinite(logits).all():
            raise ValueError("Invalid relevance scores")
        fused = logits + 25 * cosine[top]
        order = np.argsort(-fused, kind="stable")
        best = order[0]
        score = float(cosine[top[best]])
        if len(order) > 1 and fused[best] - fused[order[1]] < 0.25:
            return _missing("ambiguous subject", score)
        resolved = reader._read(choices[best], role)
        if resolved is None:
            return _missing("insufficient history", score)
        value, spans = resolved
        return Reply(value, spans, role + "/ranked", score)
