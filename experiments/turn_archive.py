"""One trusted user's dated messages in a lossless random-access token archive."""

import zlib
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from hashlib import sha256
from math import log
from struct import Struct
from unicodedata import normalize

import numpy as np

from bridge_reader import Entry
from cone import PAGE, Tape
from contrast_memory import ContrastIndex, build, concepts
from turn_calendar import timestamp

EPOCH = datetime(1970, 1, 1)
META = np.dtype([("end", "<u4"), ("date", "<i8"), ("user", "u1")])
HEADER = Struct("<4s32sIII")


def minutes(stamp):
    return (timestamp(stamp) - EPOCH) // timedelta(minutes=1)


def tokenizer_id(tok):
    return sha256(tok.to_str().encode()).digest()


@dataclass(frozen=True)
class SourceQuote:
    row: int
    tokens: tuple[int, int]
    chars: tuple[int, int]
    text: str


def pack(tok, entries):
    """Keep the entire sequence of separately tokenized messages, plus role and date."""
    if not entries:
        raise ValueError("Empty timeline")
    ids = []
    meta = np.empty(len(entries), dtype=META)
    offset = 0
    for start in range(0, len(entries), 512):
        chunk = entries[start : start + 512]
        texts = [normalize("NFC", e.body) for e in chunk]
        for i, (enc, e, text) in enumerate(
            zip(
                tok.encode_batch(texts, add_special_tokens=False),
                chunk,
                texts,
                strict=True,
            ),
            start,
        ):
            tokens = enc.ids
            if (
                not tokens
                or e.role not in ("user", "assistant")
                or text != tok.decode(tokens, skip_special_tokens=False)
            ):
                raise ValueError("Invalid role, empty or non-reversible message")
            offset += len(tokens)
            meta[i] = (offset, minutes(e.stamp), e.role == "user")
            ids.append(np.asarray(tokens, dtype="<u4"))
    tape = Tape.build(ids)
    if tape.size != offset or not np.array_equal(
        tape.read(0, tape.size), np.concatenate(ids)
    ):
        raise ValueError("Token round trip failed")
    table = zlib.compress(meta.tobytes(), 6)
    index = build([[(e.role == "user", normalize("NFC", e.body))] for e in entries])
    body = (
        HEADER.pack(
            b"TLN1", tokenizer_id(tok), len(entries), len(tape.data), len(table)
        )
        + tape.data
        + table
        + index
    )
    return sha256(body).digest() + body


class Timeline:
    """Open a trusted local archive. Public methods apply an inclusive time cutoff."""

    def __init__(self, tok, blob):
        digest, body = blob[:32], blob[32:]
        if len(body) < HEADER.size or sha256(body).digest() != digest:
            raise ValueError("Archive integrity check failed")
        magic, tid, n, a, b = HEADER.unpack_from(body)
        if (
            magic != b"TLN1"
            or tid != tokenizer_id(tok)
            or not n
            or a + b >= len(body) - HEADER.size
        ):
            raise ValueError("Wrong tokenizer or layout")
        start = HEADER.size
        self.archive_id = sha256(blob).hexdigest()
        self.tok = tok
        self.tape = Tape(body[start : start + a])
        self.meta = np.frombuffer(
            zlib.decompress(body[start + a : start + a + b]), dtype=META
        )
        self.index = ContrastIndex(body[start + a + b :])
        self.sizes = {
            "archive": len(blob),
            "ids": a,
            "dates_roles_offsets": b,
            "index": len(body) - start - a - b,
            "header": 32 + start,
        }
        end = self.meta["end"]
        if (
            len(end) != n
            or end[0] == 0
            or end[-1] != self.tape.size
            or np.any(end[1:] <= end[:-1])
            or np.any(self.meta["user"] > 1)
            or not np.array_equal(self.index.offsets, np.arange(n + 1))
            or not np.array_equal(self.index.is_user, self.meta["user"])
        ):
            raise ValueError("Inconsistent message boundaries")
        # A bounded private cache per open archive. No global cross-user page references.
        self._page = lru_cache(maxsize=8)(self.tape._page)

    def _range(self, i, cutoff):
        if (
            not 0 <= i < len(self.meta)
            or self.meta["date"][i] > cutoff
            or not self.meta["user"][i]
        ):
            raise ValueError("No accessible user message at this row")
        return int(self.meta["end"][i - 1]) if i else 0, int(self.meta["end"][i])

    def _ids(self, a, b):
        return np.concatenate(
            [
                self._page(j)[max(0, a - j * PAGE) : b - j * PAGE]
                for j in range(a // PAGE, (b - 1) // PAGE + 1)
            ]
        ).tolist()

    def entry(self, i, now):
        a, b = self._range(i, minutes(now))
        stamp = EPOCH + timedelta(minutes=int(self.meta["date"][i]))
        body = self.tok.decode(self._ids(a, b), skip_special_tokens=False)
        return Entry(stamp.strftime("%Y/%m/%d (%a) %H:%M"), "user", body)

    def search(self, q, now, limit=24):
        """Positive BM25 hits only. Document frequencies exclude every invisible turn."""
        if limit < 1:
            raise ValueError("Positive limit required")
        allowed = (self.meta["date"] <= minutes(now)) & (self.meta["user"] == 1)
        n = int(allowed.sum())
        if not n:
            return []
        length = self.index.sizes
        average = max(1.0, length[allowed].mean())
        scores = np.zeros(len(allowed))
        for word in sorted(set(concepts(q))):
            a, b = np.searchsorted(self.index.keys, [word, word + 1])
            hits = self.index.post[a:b]
            hits = hits[allowed[hits["turn"]]]
            if not len(hits):
                continue
            weight = log((1 + n) / (0.5 + len(hits)))
            ix = hits["turn"]
            tf = hits["tf"].astype(float)
            score = (
                weight * 2.2 * tf / (tf + 1.2 * (0.25 + 0.75 * length[ix] / average))
            )
            scores[ix] += score
        ids = np.flatnonzero(scores)
        selected = ids[np.argsort(-scores[ids], kind="stable")[:limit]]
        return [(int(i), float(scores[i])) for i in selected]

    def cite(self, row, now, start, stop):
        """Recover the minimal token envelope and the exact normalized character quote."""
        a, b = self._range(row, minutes(now))
        body = self.entry(row, now).body
        if not 0 <= start < stop <= len(body):
            raise ValueError("Bad character offsets")
        enc = self.tok.encode(body, add_special_tokens=False)
        if enc.ids != self._ids(a, b):
            raise ValueError("Retokenization mismatch")
        indices = [
            j
            for j, (left, right) in enumerate(enc.offsets)
            if start < right and left < stop
        ]
        if not indices:
            raise ValueError("No matching tokens")
        span = (a + indices[0], a + indices[-1] + 1)
        text = body[start:stop]
        reopened = self.tok.decode(
            self.tape.read(*span).tolist(), skip_special_tokens=False
        )
        if text not in reopened:
            raise ValueError("Cannot reopen exact quote")
        return SourceQuote(row, span, (start, stop), text)
