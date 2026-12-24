"""Private, restartable BF16 hidden rows for a layer-ordered reference audit."""

import json
import os
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import numpy as np

from check_seek import save_progress
from dense_reference import digest, raw
from staged_dense import HIDDEN


class Journal:
    def __init__(self, root, inputs):
        self.root = Path(root)
        self.inputs = inputs
        self.path = self.root / "audit.json"
        self.depth = 0
        self.root.mkdir(mode=0o700, exist_ok=True)
        if not self.path.exists() and any(self.root.iterdir()):
            raise ValueError("Use a fresh private checkpoint directory")
        if not self.path.exists():
            save_progress(self.path, {"inputs": inputs, "hashes": [], "times": []})

    def data(self, depth):
        return self.root / f"hidden-{depth}.bf16"

    def commit(self, chunks, branches, hashes, times):
        with self.writing(hashes, times) as append:
            for group in [chunks, *branches]:
                for x in group:
                    append(x)

    @contextmanager
    def writing(self, hashes, times):
        """Publish only after all rows, layer digests and timings are complete."""
        check = sha256()
        tmp = self.root / "pending.bf16"
        with tmp.open("wb") as f:

            def append(x):
                if x.ndim != 3 or x.shape != (1, x.shape[1], HIDDEN) or x.shape[1] < 1:
                    raise ValueError("Unexpected hidden geometry")
                data = raw(x).tobytes()
                f.write(data)
                check.update(data)

            yield append
            depth = len(hashes)
            if depth <= self.depth or len(times) != depth or f.tell() == 0:
                raise ValueError("Invalid audit checkpoint depth")
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self.data(depth))
        save_progress(
            self.path,
            {
                "inputs": self.inputs,
                "hashes": hashes,
                "times": times,
                "sha256": check.hexdigest(),
            },
        )
        if self.depth:
            self.data(self.depth).unlink(missing_ok=True)
        self.depth = depth

    def ready(self):
        state = json.loads(self.path.read_bytes())
        if state["inputs"] != self.inputs:
            raise ValueError("Different audit settings")
        return bool(state["hashes"])

    def validated(self, expected):
        state = json.loads(self.path.read_bytes())
        hashes = state["hashes"]
        depth = len(hashes)
        if (
            state["inputs"] != self.inputs
            or len(state["times"]) != depth
            or not 0 < depth <= len(expected)
            or hashes != expected[:depth]
        ):
            raise ValueError("Different audit settings or layer fingerprints")
        source = self.data(depth)
        if digest(source) != state["sha256"]:
            raise ValueError("Corrupt reference checkpoint")
        self.depth = depth
        return source, hashes, state["times"]

    def restore(self, widths, expected):
        source, hashes, times = self.validated(expected)
        groups = []
        with source.open("rb") as f:
            for group in widths:
                rows = []
                for width in group:
                    a = np.fromfile(f, dtype="<u2", count=HIDDEN * width)
                    x = mx.array(a.reshape(1, width, HIDDEN)).view(mx.bfloat16)
                    mx.eval(x)
                    rows.append(x)
                groups.append(rows)
            if f.read(1):
                raise ValueError("Unexpected extra reference data")
        return groups[0], groups[1:], hashes, times
