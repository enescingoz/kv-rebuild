"""Streaming and turn boundaries for one text-only Qwen4 session."""

import codecs

import numpy as np

from .corpus import END, START, STOP, ask
from .history import sha


def turn_input(enc, question, previous=None):
    """Continue the open user message, or start another after a generated reply.

    The last prediction has no KV yet. On a length cutoff it is a real token
    and must be consumed once. Both configured stops close the assistant turn
    with the canonical im_end delimiter. Retain the generated body verbatim.
    """
    if not question.strip():
        raise ValueError("Expected a nonempty question")
    if previous is None:
        return ask(enc, question)
    pending = [] if previous in STOP else [previous]
    # im_end, newline, im_start, user, newline
    return pending + END[:2] + START[-3:] + enc.encode_ordinary(question) + END


def input_hash(ids):
    return sha(np.array(ids, dtype="<u4"))


class Stream:
    """Delay partial UTF-8 characters. Do not re-tokenize generated text."""

    def __init__(self, enc, write):
        self.enc = enc
        self.write = write
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def __call__(self, token):
        part = self.decoder.decode(self.enc.decode_single_token_bytes(token))
        if part:
            self.write(part)

    def finish(self):
        part = self.decoder.decode(b"", final=True)
        if part:
            self.write(part)
