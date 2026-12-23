"""Session retrieval from a token tape. No question, labels or account IDs at build time."""

import re
import struct
import zlib
from collections import Counter
from hashlib import sha256
from itertools import pairwise

import numpy as np

# Compressed concordance + signed int8 embeddings, all referring to the same tape.
_HEADER = struct.Struct("<4s32sIII")
_POST = np.dtype([("term", "<u4"), ("session", "<u4"), ("tf", "<u4")])
_WIDTH = 384


def terms(text):
    # A 32-bit collision can add lexical matches but cannot change the tape.
    for term in re.findall(r"\w+", text.casefold()):
        yield zlib.crc32(term.encode())


def build(tape, spans, documents, encoder):
    """Each document contains an entire session plus its list of user turns.

    The caller supplies positions while ingesting the text. Only positions and
    derived search features are persisted, never a second copy of the chat.
    """
    if not spans or any(not 0 <= a < b <= tape.size for a, b in spans):
        raise ValueError("Invalid session bounds")
    if any(s[1] > t[0] for s, t in pairwise(spans)):
        raise ValueError("Overlapping sessions")
    queue, owners, postings = [], [], []
    for i, (_, (session, turns)) in enumerate(zip(spans, documents, strict=True)):
        frequencies = Counter(terms(session))
        postings.extend((term, i, tf) for term, tf in frequencies.items())
        for turn in turns:
            if turn.strip():
                queue.append(turn)
                owners.append(i)
    if not queue:
        raise ValueError("No user turns")
    order = sorted(range(len(queue)), key=lambda i: len(queue[i]))
    matrix = np.empty((len(order), _WIDTH), dtype="i1")
    for start in range(0, len(order), 32):
        ids = order[start : start + 32]
        v = encoder([queue[i] for i in ids])
        scale = np.abs(v).max(axis=1, keepdims=True)
        if not np.isfinite(v).all() or not scale.all():
            raise ValueError("Invalid embedding")
        matrix[ids] = np.rint(v * (127 / scale)).astype("i1")
    post = np.asarray(postings, dtype=_POST)
    post = post[np.argsort(post["term"], kind="stable")]
    payload = b"".join(
        (
            _HEADER.pack(
                b"CHT1", sha256(tape.data).digest(), len(spans), len(post), len(order)
            ),
            np.asarray(spans, dtype="<u4").tobytes(),
            post.tobytes(),
            np.asarray(owners, dtype="<u4").tobytes(),
            matrix.tobytes(),
        )
    )
    return sha256(payload).digest() + zlib.compress(payload, 2)


class SessionIndex:
    def __init__(self, tape, blob):
        payload = zlib.decompress(blob[32:])
        if sha256(payload).digest() != blob[:32]:
            raise ValueError("Corrupt session index")
        magic, digest, n, p, m = _HEADER.unpack_from(payload)
        if magic != b"CHT1" or not n or not m or digest != sha256(tape.data).digest():
            raise ValueError("Session index and archive do not match")
        pos = _HEADER.size
        self.spans = np.frombuffer(payload, "<u4", n * 2, pos).reshape(n, 2)
        pos += 8 * n
        self.post = np.frombuffer(payload, _POST, p, pos)
        pos += p * _POST.itemsize
        self.owners = np.frombuffer(payload, "<u4", m, pos)
        pos += m * 4
        x = (
            np.frombuffer(payload, "i1", offset=pos)
            .reshape(m, _WIDTH)
            .astype(np.float32)
        )
        self.matrix = x / np.linalg.norm(x, axis=1, keepdims=True)
        self.keys = self.post["term"].astype(np.int64)
        self.lengths = np.bincount(
            self.post["session"], weights=self.post["tf"], minlength=n
        )

    def span(self, session):
        return tuple(map(int, self.spans[session]))

    def semantic(self, vector):
        best = np.full(len(self.spans), -1.0, dtype=np.float32)
        np.maximum.at(best, self.owners, self.matrix @ vector)
        return best

    def rank(self, question, dense, start=0, stop=None):
        """Score a contiguous pool of sessions. Compute IDF within this pool."""
        n = len(self.spans)
        stop = n if stop is None else stop
        if not 0 <= start < stop <= n:
            raise ValueError("Empty or invalid pool")
        lengths = self.lengths[start:stop]
        normalizer = 1.2 * (0.25 + 0.75 * lengths / max(1, lengths.mean()))
        lexical = np.zeros(stop - start)
        for term in dict.fromkeys(terms(question)):
            lo, hi = np.searchsorted(self.keys, [term, term + 1])
            post = self.post[lo:hi]
            selected = post[(post["session"] >= start) & (post["session"] < stop)]
            if len(selected):
                ids = selected["session"] - start
                idf = np.log((stop - start + 1) / (len(ids) + 0.5))
                tf = selected["tf"].astype(float)
                lexical[ids] += idf * 2.2 * tf / (tf + normalizer[ids])
        semantic = dense[start:stop]
        combined = semantic + 0.2 * lexical / max(lexical.max(), 10)
        return {
            k: start + np.argsort(-v, kind="stable")
            for k, v in (("bm25", lexical), ("dense", semantic), ("hybrid", combined))
        }
