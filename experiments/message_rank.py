"""Rank verified excerpts inside a single user's five retrieved sessions."""

from collections import Counter, defaultdict
from math import fsum, log1p, sqrt

from contrast_memory import SECOND_PERSON, concepts


def rank(records, sessions, question, *, overlap_only=False):
    """Return a permutation of excerpt indices. Ties respect session then source order."""
    prior = {s: i for i, s in enumerate(sessions)}
    if (
        len(prior) != 5
        or len(sessions) != 5
        or any(type(s) is not int or s < 0 for s in prior)
    ):
        raise ValueError("Expected five authorized sessions in relevance order")
    query = set(concepts(question))
    terms = []
    turns = defaultdict(set)
    frequency = Counter()
    keys = []
    for item in records:
        s, t = item["session"], item["turn"]
        if (
            type(s) is not int
            or s not in prior
            or type(t) is not int
            or t < 0
            or item["role"] not in ("user", "assistant")
        ):
            raise ValueError("Invalid message metadata")
        words = set(concepts(item["text"]))
        terms.append(words)
        keys.append((s, t))
        turns[s, t].update(words & query)
        frequency.update(words & query)
    if overlap_only:
        return sorted(
            range(len(records)),
            key=lambda i: (-len(query & terms[i]), prior[keys[i][0]], i),
        )
    weight = {w: log1p((len(records) + 1) / (frequency[w] + 1)) for w in query}
    reply = bool(SECOND_PERSON.search(question))
    preferred = "assistant" if reply else "user"
    scores = []
    for record, words, (s, t) in zip(records, terms, keys, strict=True):
        direct = fsum(weight[w] for w in query & words) / (1 + len(words) / 100)
        nearby = (turns[s, t - 1] | turns[s, t + 1]) - words
        context = fsum(weight[w] for w in nearby) * (0.45 if reply else 0.2)
        speaker = 1 if record["role"] == preferred else 0.6
        scores.append((0.1 + direct + context) * speaker / sqrt(1 + prior[s]))
    remaining = set(range(len(records)))
    seen, used = Counter(), Counter()

    def priority(i):
        s, t = keys[i]
        score = scores[i] / ((1 + seen[s]) ** 0.6 * (1 + used[s, t]))
        return score, -prior[s], -i

    result = []
    while remaining:
        i = max(remaining, key=priority)
        remaining.remove(i)
        result.append(i)
        seen[keys[i][0]] += 1
        used[keys[i]] += 1
    return result
