"""Index personal relationships with names masked out, then resolve updates by date."""

import re
from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
from struct import Struct

import numpy as np

from bridge_reader import SKIP, Link, key, mentioned
from chain_search import PERSONAL, labels, property_of
from contrast_memory_eval import digest
from current_link import REVOKE
from semantic import PassageModel
from turn_archive import EPOCH, minutes

WEIGHTS = "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"
TOKENIZER = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
DT = np.dtype([("row", "<u4"), ("lo", "<u4"), ("hi", "<u4"), ("vector", "<f2", (384,))])
HEADER = Struct("<4s32s32s")
TIMEWORDS = re.compile(
    r"\b(?:currently|current|now|these days|at the moment|today|present|latest)\b",
    re.IGNORECASE,
)


def encoder(path):
    if (
        digest(path / "model.safetensors") != WEIGHTS
        or digest(path / "tokenizer.json") != TOKENIZER
    ):
        raise ValueError("Expected pinned BGE weights and tokenizer")
    return PassageModel(path)


HANDLE = re.compile(
    r"\b(?:I|we)\s+(?:follow|use|choose|pay|hire|read|subscribe to|book with|order from)\s+([a-z][a-z_0-9-]{1,45})\s+(?:for|on|as|at|to|in|with)\b",
    re.IGNORECASE,
)
GENERIC = {
    "the",
    "it",
    "a",
    "an",
    "me",
    "him",
    "her",
    "them",
    "my",
    "our",
    "you",
    "this",
    "that",
    "us",
    "by",
    "to",
    "myself",
}


def names_in(body, *, lowercase=False):
    if (
        not PERSONAL.search(body)
        or SKIP.search(body)
        or REVOKE.search(body)
        or "?" in body
    ):
        return
    found = False
    for a, b, confidence in labels(body):
        if confidence == 2 and not re.fullmatch(r"[\d_-]+", body[a:b]):
            found = True
            yield a, b
    if lowercase and not found:
        explicit = HANDLE.search(body)
        if explicit and explicit[1].casefold() not in GENERIC:
            yield explicit.span(1)
            return
        for a, b, _ in labels(body):
            if body[a:b].islower() and body[a:b].casefold() not in GENERIC:
                yield a, b


def masked(body, a, b):
    return " ".join(TIMEWORDS.sub("", body[:a] + "someone" + body[b:]).split())


def build(archive, archive_id, model, *, lowercase=False):
    """Index subject spans once, before any questions. Keep source text in the tape."""
    if archive_id != archive.archive_id:
        raise ValueError("Wrong timeline")
    records = []
    for i in np.flatnonzero(archive.meta["user"]):
        when = EPOCH + timedelta(minutes=int(archive.meta["date"][i]))
        e = archive.entry(i, when.strftime("%Y/%m/%d (%a) %H:%M"))
        for a, b in names_in(e.body, lowercase=lowercase):
            text = masked(e.body, a, b)
            if len(model.tok.encode(text).ids) > 512:
                continue
            vec = model([text])[0]
            records.append((i, a, b, vec))
    raw = (
        HEADER.pack(b"REL1", bytes.fromhex(archive_id), bytes.fromhex(WEIGHTS))
        + np.array(records, dtype=DT).tobytes()
    )
    return sha256(raw).digest() + raw


@dataclass(frozen=True)
class Match:
    row: int
    start: int
    end: int


class Relations:
    def __init__(self, archive, archive_id, blob, model):
        if len(blob) < 32 + HEADER.size or sha256(blob[32:]).digest() != blob[:32]:
            raise ValueError("Invalid relation index")
        magic, identity, weights = HEADER.unpack_from(blob, 32)
        if (
            magic != b"REL1"
            or identity.hex() != archive_id
            or weights.hex() != WEIGHTS
            or archive_id != archive.archive_id
        ):
            raise ValueError("Relation index identity mismatch")
        self.items = np.frombuffer(blob, DT, offset=32 + HEADER.size)
        if (
            np.any(self.items["row"] >= len(archive.meta))
            or np.any(self.items["lo"] >= self.items["hi"])
            or not np.all(np.isfinite(self.items["vector"]))
        ):
            raise ValueError("Invalid source ranges or vectors")
        self.archive = archive
        self.model = model

    def locate(self, question, now, threshold=0.86):
        query = " ".join(TIMEWORDS.sub("", question).split())
        vec = self.model([query])[0]
        meta = self.archive.meta[self.items["row"]]
        eligible = self.items[(meta["date"] <= minutes(now)) & (meta["user"] == 1)]
        if not len(eligible):
            return None
        vectors = eligible["vector"].astype(np.float32)
        relevance = vectors @ vec
        best = int(relevance.argmax())
        if relevance[best] < 0.5:
            return None
        similar = vectors @ vectors[best]
        # Different phrases may describe the same job. Use only similar
        # relations, with ambiguity at the newest instant resolved by refusal.
        candidates = np.flatnonzero(
            (similar >= threshold) & (relevance >= relevance[best] - 0.21)
        )
        if not len(candidates):
            return None
        current = eligible[candidates]
        dates = self.archive.meta["date"][current["row"]]
        ties = current[dates == max(dates)]
        found = {}
        for t in ties:
            p = Match(int(t["row"]), int(t["lo"]), int(t["hi"]))
            text = self.archive.entry(p.row, now).body
            if p.end > len(text):
                raise ValueError("Invalid source")
            name = text[p.start : p.end]
            if mentioned(name, question):
                return None
            found[key(name)] = p
        return next(iter(found.values())) if len(found) == 1 else None

    def ask(self, reader, question, now, threshold=0.86, limit=24):
        p = self.locate(question, now, threshold)
        rows = [p.row] if p else []
        records = [self.archive.entry(i, now) for i in rows]
        first = Link(0, p.start, p.end) if p else None
        return property_of(
            self.archive, reader, question, now, rows, records, first, limit
        )
