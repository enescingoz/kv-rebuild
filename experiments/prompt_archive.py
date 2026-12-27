"""Check the packed bytes during prompt ingestion and avoid a second disk pass.

The normal reader hashes each file before it opens the session. This reader
pins the same manifest immediately, then hashes the actual byte stream being
decoded for the first prompt. The prompt must finish before releasing a token.
Subsequent reads assume an immutable local archive, as in CheckedPrefix.
"""

import fcntl
import os
from hashlib import sha256
from threading import Lock

from native import LAYERS
from packed_kv import read_head
from prefix_trial import CheckedPrefix


def _version(stat):
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


class _DigestingReader:
    """Include both compressed page lengths and their payloads in the digest."""

    def __init__(self, stream):
        self.stream = stream
        self.digest = sha256()

    def read(self, n):
        chunk = self.stream.read(n)
        self.digest.update(chunk)
        return chunk


class PromptChecks:
    def __init__(self):
        self.files = {}
        self.checked = set()
        self.lock = Lock()
        self.sealed = False

    def register(self, path, meta):
        stat = path.stat()
        if (
            self.sealed
            or path in self.files
            or stat.st_size != meta["bytes"]
            or len(meta["sha256"]) != 64
        ):
            raise ValueError("Invalid packed KV file record")
        self.files[path] = (_version(stat), meta["sha256"])

    def read(self, path, size, target):
        if len(target) != size or path not in self.files:
            raise ValueError("Expected one complete, registered KV segment")
        expected, digest = self.files[path]
        with path.open("rb") as stream:
            fd = stream.fileno()
            if _version(os.fstat(fd)) != expected:
                raise ValueError("Packed KV changed after opening")
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            reader = stream if self.sealed else _DigestingReader(stream)
            n = read_head(reader, size, target)
            if n != expected[2] or _version(os.fstat(fd)) != expected:
                raise ValueError("Incomplete or changed packed KV file")
            if reader is not stream:
                if reader.digest.hexdigest() != digest:
                    raise ValueError("Packed KV checksum mismatch")
                with self.lock:
                    if path in self.checked:
                        raise ValueError("Repeated first-pass KV read")
                    self.checked.add(path)
        return n

    def seal(self, count):
        """Called on the main thread after joining all first-pass file workers."""
        if self.sealed:
            return
        if count <= 0 or len(self.files) != count or self.files.keys() != self.checked:
            raise ValueError("Incomplete prompt checks")
        for path, (stamp, _) in self.files.items():
            if _version(path.stat()) != stamp:
                raise ValueError("Packed KV changed during the prompt")
        self.sealed = True


class PromptArchive(CheckedPrefix):
    """Use only with a full-prompt reader that calls finish_prompt before emit."""

    def __init__(self, root, n, pool):
        if not hasattr(fcntl, "F_NOCACHE"):
            raise RuntimeError("Prompt archive requires macOS F_NOCACHE")
        self.checks = PromptChecks()
        super().__init__(root, n, pool)

    def _check_file(self, path, meta):
        self.checks.register(path, meta)

    def read_file(self, path, size, target):
        return self.checks.read(path, size, target)

    def finish_prompt(self):
        if not self.checks.sealed and self.packed_read != self.packed_bytes:
            raise ValueError("Expected one entire prompt pass before decoding")
        self.checks.seal(len(self.segments) * LAYERS * 4)
