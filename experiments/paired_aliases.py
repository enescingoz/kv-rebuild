"""Parameterized copy of the frozen alias challenge layout for new trials."""

import random
import re
from itertools import chain

import numpy as np

from check_seek import N, source
from cone import PAGE, Tape
from evidence_cases import _MONTHS, _PEOPLE, _TEAMS, CITIES, Case, _epochs
from experiment import encode


def entries_for(pairs, seed):
    """Reuse the eight record types and spacing of the earlier journal."""
    rng = random.Random(seed)
    if len(pairs) != 32 or any(len(pair) != 2 for pair in pairs):
        raise ValueError("Expected 32 pairs of subjects")
    epochs = [[] for _ in range(8)]
    teams = rng.sample(_TEAMS, len(_TEAMS))
    roles = {}
    for pair in pairs:
        # Force distinct people within a pair so the wrong subject cannot
        # earn an answer match through an accidental shared name.
        people = rng.sample(_PEOPLE, 10)
        for i, (topic, _) in enumerate(pair):
            staff = people[i * 5 : i * 5 + 5]
            team = teams.pop()
            months = sorted(rng.sample(range(12), 3))
            base, workshop = rng.sample(CITIES, 2)
            lines = [
                f"In {_MONTHS[month]}, the on-call contact for {topic} became {who}."
                for month, who in zip(months, staff[:3], strict=True)
            ] + [
                f"Team {team} audits {topic}.",
                f"Team {team} is based in {base}.",
                f"The manager for {topic} is {staff[3]}.",
                f"The deputy for {topic} is {staff[4]}.",
                f"Team {team} held a workshop in {workshop}.",
            ]
            roles[topic] = list(zip(lines[5:7], staff[3:], strict=True))
            for epoch, text in zip(_epochs(rng), lines, strict=True):
                epochs[epoch].append(text)
    for epoch in epochs:
        rng.shuffle(epoch)
    return list(chain.from_iterable(epochs)), roles


def paired_fixture(tok, n, *, pairs, seed):
    """Return the plain-comment tape and a separate list of 64 graded questions."""
    if not PAGE <= n <= N:
        raise ValueError("Use 65,536 to 4,194,304 tokens")
    entries, roles = entries_for(pairs, seed)
    stream = np.fromiter(
        chain.from_iterable(source(tok, "python", n)), dtype="<u4", count=n
    )
    prefix, suffix = encode(tok, "\n# "), encode(tok, "\n")
    rng = random.Random(seed + 1)
    spans = {}
    for i, text in enumerate(entries):
        body = encode(tok, text)
        record = prefix + body + suffix
        left, right = i * n // len(entries), (i + 1) * n // len(entries)
        if len(record) > right - left:
            raise ValueError("Note exceeds slot")
        offset = rng.randint(left, right - len(record))
        stream[offset : offset + len(record)] = record
        start = offset + len(prefix)
        spans[text] = (start, start + len(body))
    tape = Tape.build([stream])

    rng = random.Random(seed + 2)
    subjects = list(chain.from_iterable(pairs))
    rng.shuffle(subjects)
    cases = []
    for i, (topic, phrase) in enumerate(subjects):
        deputy = i % 2
        sentence, answer = roles[topic][deputy]
        question = (
            f"Who acts as second in command on {phrase}?"
            if deputy
            else f"Who oversees {phrase}?"
        )
        if set(re.findall("[a-z]+", question.lower())) & set(
            re.findall("[a-z]+", sentence.lower())
        ):
            raise ValueError("Question and evidence share a word")
        cases.append(Case("paraphrase", question, answer, (spans[sentence],)))
    rng.shuffle(cases)
    return tape, cases
