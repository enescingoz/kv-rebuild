"""Private, restartable BF16 hidden rows for a layer-ordered reference audit."""

import json
import os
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
        depth = len(hashes)
        if depth <= self.depth or len(times) != depth:
            raise ValueError("Invalid audit checkpoint depth")
        check = sha256()
        tmp = self.root / "pending.bf16"
        with tmp.open("wb") as f:
            for group in [chunks, *branches]:
                for x in group:
                    if x.shape != (1, x.shape[1], HIDDEN):
                        raise ValueError("Unexpected hidden geometry")
                    data = raw(x).tobytes()
                    f.write(data)
                    check.update(data)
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

    def restore(self, widths, expected):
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
        self.depth = depth
        return groups[0], groups[1:], hashes, state["times"]
