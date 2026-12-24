"""Reopen a compressed local-attention stream immediately after retrieved evidence."""

import re
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import mlx.core as mx
import numpy as np

from check_seek import state_digest, step
from cone import Tape, carry, seek
from direct_seek import predict
from experiment import encode
from native import State, generate
from pages import STEP


@dataclass(frozen=True)
class Prefix:
    """Expose a prefix in fixed-width blocks. Fill future positions with zero.

    MLX BF16 linear algebra is sensitive to matrix shape. A partial last block
    must use the original 64 rows. The causal mask shields all earlier positions.
    """

    tape: Tape
    end: int

    def __post_init__(self):
        if type(self.end) is not int or not 0 < self.end <= self.tape.size:
            raise ValueError("End must be a positive token count in this archive")

    @property
    def size(self):
        return (self.end + STEP - 1) // STEP * STEP

    def read(self, start, stop):
        if not 0 <= start < stop <= self.size:
            raise ValueError("Invalid prefix read")
        if stop <= self.end:
            return self.tape.read(start, stop)
        padded = np.zeros(stop - start, dtype="<u4")
        if start < self.end:
            padded[: self.end - start] = self.tape.read(start, self.end)
        return padded


@dataclass(frozen=True)
class Cursor:
    """One last hidden vector, visible pre-eviction cache and absolute end offset."""

    hidden: mx.array
    cache: State
    end: int

    def consume(self, model, ids):
        """Append IDs on a new branch, respecting the original eviction boundaries."""
        if not ids:
            raise ValueError("Empty continuation")
        position = self.end
        state = self.cache
        i = 0
        while i < len(ids):
            if position % STEP == 0:
                state = carry(state)
            count = min(len(ids) - i, STEP - position % STEP)
            h, state = step(model, state, ids[i : i + count])
            position += count
            i += count
        return Cursor(h[:, -1:, :], state, position)

    def greedy(self, model, count):
        cursor = self
        for i in range(count):
            token, scores = predict(model, cursor.hidden)
            yield token, scores
            if i + 1 < count:
                cursor = cursor.consume(model, [token])

    def signature(self, model, count):
        if count < 1:
            raise ValueError("At least one prediction is required")
        logits = sha256()
        tokens = []
        size = 0
        for token, scores in self.greedy(model, count):
            logits.update(np.asarray(scores.view(mx.uint16), dtype="<u2").tobytes())
            size += scores.size
            tokens.append(token)
        return {
            "tokens": tokens,
            "logits_sha256": logits.hexdigest(),
            "logits_count": size,
            "kv_sha256": state_digest(self.cache),
            "kv_elements": self.cache.nbytes // 2,
            "hidden_sha256": sha256(
                np.asarray(self.hidden.view(mx.uint16), dtype="<u2").tobytes()
            ).hexdigest(),
        }


def truncate(result, end):
    """Discard masked placeholder rows and keep the original unrotated KV."""
    hidden, state = result
    n = (end - 1) % STEP + 1
    visible = state.size - STEP + n
    if visible < 1 or hidden.shape[1] != STEP:
        raise ValueError("Expected a complete pre-eviction block")
    h = mx.take(hidden, mx.array([n - 1], dtype=mx.int32), axis=1)
    cache = state.gather(np.arange(visible))
    mx.eval(h, cache.kv)
    return Cursor(h, cache, end)


def rewind(model, tape, end):
    """Reconstruct the cursor after exactly end tokens. End is exclusive."""
    prefix = Prefix(tape, end)
    result = seek(model, prefix, prefix.size // STEP - 1)
    return truncate(result, end)


def answer(model, tok, state, question):
    # Only the original question follows the cached context. Score the first
    # name emitted after the prompt. No subject or answer from the event parser.
    prompt = encode(tok, "\n# Question: " + question + "\n# Answer:")
    text = tok.decode(generate(model, state, prompt, 6))
    match = re.match(r"\s*([A-Za-z]+)(?![A-Za-z])", text)
    return {"text": text, "name": match.group(1) if match else ""}


class Engine:
    """A locator only supplies offsets. No predicted answer enters the model."""

    def __init__(self, model, tape, locator):
        if locator.tape is not tape:
            raise ValueError("Locator belongs to another archive")
        self.model = model
        self.tape = tape
        self.locator = locator

    def find(self, question):
        spans = self.locator.locate(question)
        if not all(0 <= a < b <= self.tape.size for a, b in spans):
            raise ValueError("Out of range evidence")
        return tuple(spans)

    def resume(self, question):
        """For multiple matches the caller must explicitly pick a branch."""
        spans = self.find(question)
        if len(spans) != 1:
            return None
        return rewind(self.model, self.tape, spans[0][1])


class QuotedTokens:
    """Find exact token sequences including occurrences spanning archive pages."""

    def __init__(self, tape):
        self.tape = tape

    def locate(self, query):
        return [(int(i), int(i) + len(query)) for i in self.tape.find(query)]


class Roles:
    """An adapter for the event reader. Only the ranges cross the API boundary."""

    def __init__(self, reader):
        self.reader = reader
        self.tape = reader.reader.tape

    def locate(self, query):
        return self.reader.ask(query).evidence


@dataclass(frozen=True)
class History:
    """Treat just one range of the tape as an independent local-attention history.

    Offsets, including the sink positions and 64-token boundaries, are relative
    to the start of the history. Only the caller can establish the right scope.
    """

    tape: Tape
    start: int
    stop: int

    def __post_init__(self):
        if (
            type(self.start) is not int
            or type(self.stop) is not int
            or not 0 <= self.start < self.stop <= self.tape.size
        ):
            raise ValueError("History outside the archive")

    @property
    def size(self):
        return self.stop - self.start

    def read(self, start, stop):
        if not 0 <= start < stop <= self.size:
            raise ValueError("Range outside this history")
        return self.tape.read(self.start + start, self.start + stop)


def resume_session(model, tape, spans, lo, hi, session):
    """Rewind to the end of a relative session rank inside an explicit scope."""
    if not 0 <= lo < hi <= len(spans) or not 0 <= session < hi - lo:
        raise ValueError("Session outside this history")
    scope = History(tape, int(spans[lo][0]), int(spans[hi - 1][1]))
    start, stop = map(int, spans[lo + session])
    if not scope.start <= start < stop <= scope.stop:
        raise ValueError("Invalid session range")
    return rewind(model, scope, stop - scope.start)


@dataclass(frozen=True)
class ConversationBranch:
    """A proposed location, not a claim that the session contains an answer."""

    session: int
    cursor: Cursor
    search_s: float
    rewind_s: float


def resume_conversation(model, reader, question, lo, hi):
    """Search [lo, hi) and return the top session's cursor before adding new text.

    Each scope must contain consecutive sessions from a single history. The
    returned session number and cursor position are both relative to that scope.
    """
    if not question.strip() or not 0 <= lo < hi <= len(reader.index.spans):
        raise ValueError("Supply a question and a nonempty session range")
    t = perf_counter()
    ranking, _ = reader.search(question, {"own": (lo, hi)})
    choices = ranking["own"]["fused"]
    if not choices:
        raise ValueError("No matching session")
    chosen = int(choices[0]) - lo
    found = perf_counter()
    cursor = resume_session(model, reader.tape, reader.index.spans, lo, hi, chosen)
    return ConversationBranch(chosen, cursor, found - t, perf_counter() - found)
