"""KV Rebuild — lossless, verifiable long-term memory layer (Goal 1).

Public API:
    from memory import MemoryStore, ingest_devlogs, build_embeddings, search, answer_question
"""

from .answer import answer_question, choose_reader  # noqa: F401
from .index import build_embeddings  # noqa: F401
from .ingest import (  # noqa: F401
    build_token_tape,
    ingest_chatgpt,
    ingest_devlogs,
    ingest_files,
    ingest_jsonl,
    tape_text,
)
from .retrieve import evidence_pack, search  # noqa: F401
from .store import MemoryStore  # noqa: F401
from .tape import Tape  # noqa: F401

__version__ = "0.1.0"
