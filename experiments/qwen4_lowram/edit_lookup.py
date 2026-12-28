"""Offer draft continuations from the current user message for code edits.

A rename seen in already emitted text can predict the next occurrence of the
same change. The scratch copy is never fed back into the saved prompt. Every
suggestion must pass the regular target model, including the first mismatch.
"""

import itertools
import re
from collections import defaultdict
from difflib import SequenceMatcher

PIECES = re.compile(r"\w+|\s+|[^\s\w]")


def substitutions(source, output):
    """Look for one identifier changing inside an otherwise copied span."""
    edits = {}
    matches = SequenceMatcher(
        None, source, output, autojunk=False
    ).get_matching_blocks()
    for left, right in itertools.pairwise(matches):
        i, j = left.a + left.size, left.b + left.size
        if left.size < 4 or right.size < 2 or i + 1 != right.a or j + 1 != right.b:
            continue
        old, new = source[i], output[j]
        if (
            min(len(old), len(new)) > 2
            and old.isidentifier()
            and new.isidentifier()
            and old != new
        ):
            edits[old] = new
    return edits


class EditLookup:
    """Only the proposal index is bounded. The target retains all input tokens."""

    def __init__(self, enc, prompt, *, learn=True):
        self.enc = enc
        self.last_check = 0
        self.changes = {}
        # Large inputs must not trigger quadratic alignment. They can still
        # yield exact token matches from the tail of the supplied text.
        text = prompt[-32768:]
        pieces = PIECES.findall(text) if learn and len(prompt) <= 16384 else []
        self.source = pieces if len(pieces) <= 2048 else []
        self._index(text)

    def _index(self, text):
        self.tokens = self.enc.encode_ordinary(text)[-16384:]
        self.ends = defaultdict(list)
        for end, token in enumerate(self.tokens[:-1], 1):
            self.ends[token].append(end)

    def _match(self, emitted):
        longest, position = 0, 0
        for end in reversed(self.ends.get(emitted[-1], ())[-128:]):
            n = 1
            while (
                n < min(len(emitted), end, 24)
                and self.tokens[end - n - 1] == emitted[-n - 1]
            ):
                n += 1
            if n > longest:
                longest, position = n, end
                if n == 24:
                    break
        return longest, position

    def draft(self, emitted, limit):
        if not emitted or limit <= 0:
            return []
        n, end = self._match(emitted)
        if self.source and n < 6 and len(emitted) - self.last_check >= 6:
            self.last_check = len(emitted)
            output = PIECES.findall(self.enc.decode(emitted[-1024:]))
            if len(output) <= 2048:
                changes = substitutions(self.source, output)
                if changes != self.changes:
                    self.changes = changes
                    self._index("".join(changes.get(w, w) for w in self.source))
                    n, end = self._match(emitted)
        # A single token can mark the beginning of a code block, but it is
        # ambiguous when the source contains several possible continuations.
        if not n or (n == 1 and len(self.ends[emitted[-1]]) != 1):
            return []
        return self.tokens[end : end + min(7, limit)]
