"""Grounded answers for short English assignment and location logs.

This domain-specific reader extracts a small set of relations. It indexes
subjects and source spans. Values and dates come from the tape at query time.
No question or grading data enter index construction.
"""

import json
import re
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from semantic import comments


def _pattern(body):
    return re.compile(r"\b(?:" + body + r")\b", re.IGNORECASE)


# Relation vocabulary, shared by statements and questions. These are the
# supported operations, not an ontology of the subjects being discussed.
_ROLES = {
    "contact": _pattern(
        r"on[- ]call(?: (?:contact|officer|lead|rotation))?|contact|pager|"
        r"point of contact|point person|duty officer|on duty|after[- ]hours|"
        r"duty roster|call duty|duty contact|hotline"
    ),
    "deputy": _pattern(
        r"deput(?:y|i[sz]es?)|substitute|back[- ]?up|alternate|"
        r"second[- ]in[- ]command|vice[- ]chief|assistant manager|stand[- ]in|"
        r"fills? in|stands? in|understudy|second(?:ary)? lead|vice[- ]chair"
    ),
    "lead": _pattern(
        r"manager|manag(?:es|ing)|oversees?|oversight|supervis(?:es|or)|"
        r"heads?|heading|leads?|led|runs?|in charge|responsible|owner|owns?|"
        r"director|main person|coordinat(?:es|or)|supervising|directs?|handles?|"
        r"looks? after|takes? charge|taking charge|leadership"
    ),
    "audit": _pattern(
        r"(?:audit|review|inspect|check|examin)(?:e|es|s|ed|ing)?|"
        r"handles?|responsible|assigned|monitor(?:s|ing)?|oversees?|"
        r"oversight|in charge|assess(?:es|ed|ing)?|evaluat(?:e|es|ed|ing)"
    ),
    "base": _pattern(
        r"based?|offices?|headquarters?|headquartered|located|operates? (?:from|in|out of)|"
        r"works? (?:from|out of)|stationed|head office|HQ|home"
    ),
    "meeting": _pattern(
        r"workshops?|seminars?|training|meetings?|conferences?|retreats?|"
        r"events?|gatherings?|sessions?|summits?"
    ),
}
_PLACE = _pattern(r"where|city|town|location|place|venue|which site")
_PREVIOUS = _pattern(
    r"previous(?:ly)?|prior|before|preced(?:ed|ing)|former(?:ly)?|penultimate|predecessor"
)
_GROUP = re.compile(
    r"\b(?:[Tt]eam|[Gg]roup|[Ss]quad|[Cc]rew|[Uu]nit) ([A-Z][a-z]+)\b"
    r"|\b(?!The\b)([A-Z][a-z]+) (?:team|group|squad|crew|unit)\b"
)
_MONTHS = "january february march april may june july august september october november december"
_DATE = _pattern(_MONTHS.replace(" ", "|"))
_NAME = re.compile(r"\b[A-Z][a-z]+\b")
_SCAFFOLD = _pattern(
    r"who|whose|what|which|where|that|the|a|an|is|are|was|were|be|been|has|have|had|"
    r"does|did|do|would|for|from|at|of|by|to|in|with|as|on|out|its|our|"
    r"about|effective|starting|during|since|after|until|next|assignment|handoff|"
    r"official|primary|main|takes?|handed|entrusted|responsibility|covers?|handover|"
    r"current(?:ly)?|latest|now|today|new|just|last|immediately|most recent|"
    r"became|becomes|named|appointed|change|switch|acts?|serves?|took over|"
    r"team|group|squad|crew|unit|hold|held|host(?:s|ed)?|ran|conduct(?:s|ed)?|"
    r"organise[ds]?|organize[ds]?|took place|occurred|happen(?:ed)?|served"
)


def _key(text, role):
    text = _ROLES[role].sub(" ", text.replace("'s", " "), count=1)
    for pattern in (_PREVIOUS, _SCAFFOLD):
        text = pattern.sub(" ", text)
    return " ".join(re.findall("[a-z0-9]+", text.casefold()))


def _person_role(text):
    for role in ("contact", "deputy", "lead"):
        if _ROLES[role].search(text):
            return role
    return None


def _fact(text):
    """Extract (relation, subject, value, month) from one supported statement."""
    if re.search(r"\?|\b(not|never|might|could|should|if)\b", text, re.IGNORECASE):
        return None
    dates = _DATE.findall(text)
    if len(dates) > 1:
        return None
    month = 1 + _MONTHS.split().index(dates[0].lower()) if dates else None
    text = _DATE.sub(" ", text)
    group = _GROUP.search(text)
    if group:
        team = group[1] or group[2]
        text = text[: group.start()] + " " + text[group.end() :]
        if _ROLES["audit"].search(text):
            subject = _key(text, "audit")
            return ("audit", subject, team, month) if subject else None
        role = next((r for r in ("meeting", "base") if _ROLES[r].search(text)), None)
    else:
        role = _person_role(text)
    if role is None:
        return None
    # Require a single named value. Skip ambiguous multi-name clauses.
    candidates = [
        m
        for m in _NAME.finditer(text)
        if not _SCAFFOLD.fullmatch(m[0]) and not _ROLES[role].fullmatch(m[0])
    ]
    if len(candidates) != 1:
        return None
    name = candidates[0]
    key = (
        team.casefold()
        if group
        else _key(text[: name.start()] + " " + text[name.end() :], role)
    )
    return (role, key, name[0], month) if key else None


def _intent(text):
    if _DATE.search(text) or re.search(r"\b(not|never|except)\b", text, re.IGNORECASE):
        return None
    if _PLACE.search(text):
        target = "base" if _ROLES["base"].search(text) else "meeting"
        if not _ROLES[target].search(text):
            return None
        subject = _PLACE.sub(" ", _ROLES[target].sub(" ", text))
        return "audit", _key(subject, "audit"), target
    role = _person_role(text)
    if role:
        return role, _key(text, role), None
    return None


def build_events(tok, tape, encoder, *, documents=None):
    """Write a checksummed, tape-bound event index, without the answer fields."""
    postings = {}
    count = 0
    if documents is None:
        documents = comments(tok, tape)
    for a, b, text in documents:
        if not 0 <= a < b <= tape.size:
            raise ValueError("Invalid source span")
        count += 1
        fact = _fact(text)
        if fact:
            role, key, _, _ = fact
            postings.setdefault(key, {}).setdefault(role, []).append((a, b))
    header = {
        "format": "EV1",
        "tape": sha256(tape.data).hexdigest(),
        "candidates": count,
        "postings": postings,
    }
    subjects = list(postings)
    out = bytearray(json.dumps(header, separators=(",", ":")).encode() + b"\n")
    for j in range(0, len(subjects), 32):
        batch = subjects[j : j + 32]
        x = encoder(batch)
        if x.shape != (len(batch), 384):
            raise ValueError("Expected 384-dimensional embeddings")
        scale = np.abs(x).max(axis=1, keepdims=True)
        if not np.isfinite(scale).all() or (scale == 0).any():
            raise ValueError("Invalid topic vector")
        out.extend(np.rint(127 * x / scale).astype("i1").tobytes())
    return sha256(out).digest() + out


@dataclass(frozen=True)
class Reply:
    answer: str
    evidence: tuple[tuple[int, int], ...]
    rule: str
    score: float


def _missing(why, score=0.0):
    return Reply("Unknown", (), why, score)


class EventMemory:
    def __init__(self, tok, tape, blob, encoder):
        if len(blob) < 32 or sha256(blob[32:]).digest() != blob[:32]:
            raise ValueError("Corrupt event index")
        head, raw = blob[32:].split(b"\n", 1)
        data = json.loads(head)
        if data["format"] != "EV1" or data["tape"] != sha256(tape.data).hexdigest():
            raise ValueError("Event index does not match this tape")
        self.tok, self.tape, self.encoder = tok, tape, encoder
        self.candidates = data["candidates"]
        self.postings = data["postings"]
        self.subjects = list(self.postings)
        x = (
            np.frombuffer(raw, dtype="i1")
            .reshape(len(self.postings), 384)
            .astype(np.float32)
        )
        self.vectors = x / np.linalg.norm(x, axis=1, keepdims=True)

    def _match(self, key, role):
        if key in self.postings:
            return key, 1.0
        ids = [i for i, s in enumerate(self.subjects) if role in self.postings[s]]
        if not ids or not key:
            return None, 0.0
        query = self.encoder([key])[0]
        norm = np.linalg.norm(query)
        if not np.isfinite(norm) or not norm:
            raise ValueError("Invalid query vector")
        scores = self.vectors[ids] @ (query / norm)
        ranked = np.argsort(-scores, kind="stable")
        score = float(scores[ranked[0]])
        if score < 0.65 or (len(ranked) > 1 and score - scores[ranked[1]] < 0.005):
            return None, score
        return self.subjects[ids[ranked[0]]], score

    def _read(self, key, role, previous=False):
        events = []
        for a, b in self.postings.get(key, {}).get(role, ()):
            text = self.tok.decode(
                self.tape.read(a, b).tolist(), skip_special_tokens=False
            )
            fact = _fact(text)
            if not fact or fact[:2] != (role, key):
                raise ValueError("Posting unsupported by the tape")
            events.append((fact[3], (a, b), fact[2]))
        if len(events) <= int(previous):
            return None
        # Dated updates are ordered by month even if the tape is out of order.
        months = [m for m, _, _ in events]
        if any(months):
            if None in months or len(set(months)) != len(months):
                return None
            events.sort()
        else:
            events.sort(key=lambda x: x[1])
        return events[-1 - int(previous)][2], tuple(span for _, span, _ in events)

    def ask(self, question):
        intent = _intent(question)
        if not intent:
            return _missing("unsupported")
        role, topic, destination = intent
        key, score = self._match(topic, role)
        if key is None:
            return _missing("uncertain subject", score)
        previous = bool(_PREVIOUS.search(question))
        resolved = self._read(key, role, previous)
        if not resolved:
            return _missing("insufficient history", score)
        answer, evidence = resolved
        if destination:
            place = self._read(answer.casefold(), destination)
            if not place:
                return _missing("missing link", score)
            answer, support = place
            return Reply(answer, evidence + support, "audit+" + destination, score)
        return Reply(
            answer, evidence, role + ("/previous" if previous else "/latest"), score
        )
