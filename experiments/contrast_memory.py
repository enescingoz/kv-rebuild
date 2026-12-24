"""CPU lexical retrieval from session turns. No model or training corpus."""

import re
import zlib
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from math import log
from struct import Struct

import numpy as np

# Each term belongs to a turn. Session boundaries and speakers are separate.
POST = np.dtype([("term", "<u4"), ("turn", "<u4"), ("tf", "<u4")])
HEADER = Struct("<4sII")
WORDS = re.compile(r"\w+")
SECOND_PERSON = re.compile(r"\b(?:you|your)\b", re.IGNORECASE)
STOP = frozenset(
    WORDS.findall("""a an and are as at be been by can could did do does for from had has have
he her here him his how i if in into is it its me my of on or our she so that the their
them there they this to was we were what when where which who why will with would
you your t s am any about""")
)


@lru_cache(maxsize=65536)
def stem(token):
    """A small English suffix heuristic. As in the baseline, hashes can collide."""
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 4 and token.endswith(("ches", "shes", "xes", "sses")):
        token = token[:-2]
    elif (
        len(token) > 3
        and token.endswith("s")
        and not token.endswith(("ss", "is", "us"))
    ):
        token = token[:-1]
    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    if len(token) > 3 and token.endswith("e"):
        token = token[:-1]
    return zlib.crc32(token.encode())


def concepts(text):
    return (stem(t) for t in WORDS.findall(text.casefold()) if t not in STOP)


def build(sessions):
    """Serialize (is_user, text) turns grouped by session. No query inputs."""
    offsets, roles = [0], bytearray()

    def postings():
        for turns in sessions:
            for user, line in turns:
                i = len(roles)
                roles.append(int(user))
                for key, count in Counter(concepts(line)).items():
                    yield key, i, count
            offsets.append(len(roles))

    post = np.fromiter(postings(), dtype=POST)
    if len(offsets) == 1:
        raise ValueError("Empty session list")
    post = post[np.argsort(post["term"], kind="stable")]
    data = b"".join(
        [
            HEADER.pack(b"TRN1", len(offsets) - 1, len(roles)),
            np.asarray(offsets, dtype="<u4").tobytes(),
            roles,
            post.tobytes(),
        ]
    )
    return sha256(data).digest() + zlib.compress(data, 2)


def normalizer(lengths):
    return 1.2 * (0.25 + 0.75 * lengths / max(1, lengths.mean()))


def peak(turn_scores, owners, n):
    best = np.zeros(n)
    np.maximum.at(best, owners, turn_scores)
    return best


class ContrastIndex:
    """Rank an authorized, contiguous range of sessions using words in their turns."""

    def __init__(self, blob):
        try:
            raw = zlib.decompress(blob[32:])
        except zlib.error as exc:
            raise ValueError("Invalid compressed index") from exc
        if sha256(raw).digest() != blob[:32] or len(raw) < HEADER.size:
            raise ValueError("Corrupt turn index")
        magic, n, m = HEADER.unpack_from(raw)
        if magic != b"TRN1" or not n:
            raise ValueError("Invalid turn index")
        self.offsets = np.frombuffer(raw, "<u4", n + 1, HEADER.size)
        pos = HEADER.size + 4 * (n + 1)
        self.is_user = np.frombuffer(raw, "?", m, pos)
        self.post = np.frombuffer(raw, POST, offset=pos + m)
        self.keys = self.post["term"].astype(np.int64)
        if (
            self.offsets[0]
            or self.offsets[-1] != m
            or np.any(self.offsets[1:] < self.offsets[:-1])
            or np.any(self.post["turn"] >= m)
            or np.any(self.keys[1:] < self.keys[:-1])
        ):
            raise ValueError("Invalid turn index bounds")
        self.sizes = np.bincount(
            self.post["turn"], weights=self.post["tf"], minlength=m
        )

    def _scores(self, question, lo, hi):
        if not 0 <= lo < hi < len(self.offsets):
            raise ValueError("Invalid search scope")
        n = hi - lo
        a, b = self.offsets[lo], self.offsets[hi]
        if a == b:
            return np.zeros((4, n))
        owners = np.repeat(np.arange(n), np.diff(self.offsets[lo : hi + 1]))
        user = self.is_user[a:b]
        sizes = self.sizes[a:b]
        total_norm = normalizer(np.bincount(owners, weights=sizes, minlength=n))
        user_norm = normalizer(np.bincount(owners, weights=sizes * user, minlength=n))
        turn_norm = normalizer(sizes)
        utterance = np.zeros(len(user))
        total, personal = np.zeros((2, n))
        for term in dict.fromkeys(concepts(question)):
            start, stop = np.searchsorted(self.keys, [term, term + 1])
            post = self.post[start:stop]
            post = post[(post["turn"] >= a) & (post["turn"] < b)]
            if not len(post):
                continue
            ix = post["turn"] - a
            tf = post["tf"].astype(float)
            doc = owners[ix]
            # IDF counts sessions, including when measuring individual turns.
            counts = np.bincount(doc, weights=tf, minlength=n)
            idf = log((n + 1) / (np.count_nonzero(counts) + 0.5))
            total += idf * 2.2 * counts / (counts + total_norm)
            utterance[ix] += idf * 2.2 * tf / (tf + turn_norm[ix])
            counts = np.bincount(doc, weights=tf * user[ix], minlength=n)
            user_idf = log((n + 1) / (np.count_nonzero(counts) + 0.5))
            personal += user_idf * 2.2 * counts / (counts + user_norm)
        return (
            total,
            personal,
            peak(utterance, owners, n),
            peak(utterance * user, owners, n),
        )

    def rank(self, question, lo=0, hi=None):
        """Return global session positions, with ablations for paired comparisons."""
        if hi is None:
            hi = len(self.offsets) - 1
        total, personal, best, user_best = self._scores(question, lo, hi)
        # Second-person questions may ask about an earlier assistant response.
        weight = 0.1 if SECOND_PERSON.search(question) else 1.0
        scores = {
            "stems": total,
            "turn": total + best,
            "speaker": total + best + weight * (personal + 2 * user_best),
        }
        return {
            method: lo + np.argsort(-s, kind="stable") for method, s in scores.items()
        }
