"""Optional bounded, verified turn log for the single-writer Qwen4 terminal.

Keep the previous full snapshot (or the empty state). A short turn records
each recurrent layer's input, the new sparse rows and the final PLE state.
Replay just the recurrent updates before accepting the log and on restart.
Long turns and numerical disagreements use the ordinary full checkpoint.
"""

import hashlib
import io
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import numpy as np

from .history import LAYERS, save_json, sha
from .rewind import GDN, _project, transition
from .weights import REVISION, lang, raw

MAX_TURN = 320
MAX_STEPS = 512
MAX_TURNS = 16
V3 = 3


def _stamp(tensors):
    """Bind names, shapes, dtypes and raw representations, including signed zero."""
    h = hashlib.sha256()
    for name, value in sorted(tensors.items()):
        h.update(f"{name}:{value.shape}:{value.dtype}\n".encode())
        h.update(np.ascontiguousarray(raw(value)))
    return h.hexdigest()


def _apply(layer, x, prompt, prev):
    # Prompt QKV uses the native multi-row product. Singleton decode and
    # verified drafts share row-invariant reductions on the pinned runtime.
    def projection(pr, rows):
        first = mx.contiguous(rows[:, :prompt])
        y = (
            pr(first)
            if pr is layer.in_proj_qkv
            else lang._row_invariant_quantized_projection(pr, first)
        )
        if rows.shape[1] == prompt:
            return y
        return mx.concatenate([y, _project(pr, rows[:, prompt:])], axis=1)

    if prev[0] is None:
        prev = (
            mx.zeros((1, 3, 8192), mx.bfloat16),
            mx.zeros((1, 32, 128, 128), mx.float32),
        )
    return transition(layer, x, *prev, project=projection)


class _Observe:
    """Pass real prefill and singleton inputs through unchanged."""

    def __init__(self, inner, trace, index):
        self.inner, self.trace, self.index = inner, trace, index

    def __call__(self, x, **kwargs):
        self.trace.note(self.index, x)
        return self.inner(x, **kwargs)

    def __getattr__(self, key):
        return getattr(self.inner, key)


class Turn:
    def __init__(self, net, cache, prompt):
        self.net = net
        self.start = cache[3].offset
        self.prompt = prompt
        self.previous = {i: tuple(cache[i].cache[:2]) for i in GDN}
        self.rows = {i: [] for i in GDN}
        self.enabled = 0 < prompt <= MAX_TURN
        self.length = 0

    def note(self, i, x):
        if not self.enabled:
            return
        if i == 0:
            self.length += x.shape[1]
            # A speculative pass can end in seven rejected positions.
            if self.length > MAX_TURN + 7:
                self.enabled = False
                self.rows.clear()
                self.previous.clear()
                return
        self.rows[i].append(x)

    def keep(self, n):
        if self.enabled:
            self.length -= self.rows[0][-1].shape[1] - n
            for rows in self.rows.values():
                rows[-1] = rows[-1][:, :n]

    @contextmanager
    def observe(self):
        layers = self.net.model.layers
        original = {i: layers[i].linear_attn for i in GDN}
        try:
            for i, layer in original.items():
                layers[i].linear_attn = _Observe(layer, self, i)
            yield
        finally:
            for i, layer in original.items():
                layers[i].linear_attn = layer

    def verified_rows(self, state):
        """Never commit a cheaper representation unless its replay matches."""
        if not self.enabled or not self.prompt <= self.length <= MAX_TURN:
            return None
        out, valid = {}, []
        for i in GDN:
            x = mx.concatenate(self.rows[i], axis=1)
            if x.shape != (1, self.length, 2048) or x.dtype != mx.bfloat16:
                return None
            out[f"x.{i}"] = x
            layer = self.net.model.layers[i].linear_attn
            for j, restored in enumerate(
                _apply(layer, x, self.prompt, self.previous[i])
            ):
                actual = state[f"{i}.{j}"]
                if actual.dtype != restored.dtype or actual.shape != restored.shape:
                    return None
                valid.append(
                    mx.array_equal(actual.view(mx.uint16), restored.view(mx.uint16))
                )
        return out if mx.all(mx.stack(valid)).item() else None


def _file(root, index):
    if not 0 <= index < MAX_TURNS:
        raise ValueError("Invalid live log entry")
    return root / f"live-step-{index}.safetensors"


def _write(path, data):
    with tempfile.TemporaryDirectory(dir=path.parent) as d:
        file = Path(d) / "step.safetensors"
        mx.save_safetensors(str(file), data)
        os.chmod(file, 0o600)
        with file.open("rb") as src:
            os.fsync(src.fileno())
            checksum = sha(src.read())
        file.replace(path)
    return checksum


def compact(root, prev, spans, state, turn, slot, paged):
    """A new step is unreachable until the manifest is atomically replaced."""
    if turn is None or not turn.enabled:
        return False
    start = prev.get("count", 0)
    n = state["ids"].size
    if start != turn.start or prev.get("slot", 0) != slot:
        raise ValueError("Stale log writer")
    anchor = prev.get("anchor", start)
    steps = prev.get("steps", [])
    if (
        n != start + turn.length
        or n - anchor > MAX_STEPS
        or len(steps) >= MAX_TURNS
        or bool(prev.get("spans")) != paged
    ):
        return False
    data = turn.verified_rows(state)
    if data is None:
        return False
    for name in ("1.2", "1.3", "pending"):
        data[name] = state[name]
    data["ids"] = state["ids"][start:]
    for i in LAYERS:
        if paged:
            # Full blocks have already gone through the append-only writer.
            for j in range(3):
                name = f"{i}.{j}"
                if name in state:
                    data[name] = state[name]
        else:
            for j in range(4):
                name = f"{i}.{j}"
                value = state[name]
                if j < 2:
                    data[name] = value[:, :, start:]
                elif j == 2:
                    data[name] = value[:, start:]
                else:
                    data[name] = value[..., start:]
            # At most 1,023 pooled rows per layer before spilling to disk.
            if f"{i}.pool" in state:
                data[f"{i}.pool"] = state[f"{i}.pool"]
    checksum = _write(_file(root, len(steps)), data)
    entry = {"sha256": checksum, "length": turn.length, "prompt": turn.prompt}
    save_json(
        root / "live.json",
        {
            "version": V3,
            "revision": REVISION,
            "count": n,
            "slot": slot,
            "pending": int(state["pending"].item()),
            "spans": spans,
            "anchor": anchor,
            "sha256": prev.get("sha256"),
            "steps": [*steps, entry],
            "recovered_sha256": _stamp(state),
        },
    )
    return True


def _load(path, expected):
    body = path.read_bytes()
    if sha(body) != expected:
        raise ValueError("Damaged live log or anchor")
    return mx.load(io.BytesIO(body), format="safetensors")


def recover(root, record, net):
    """Regenerate only QKV, gates, convolution and recurrent states."""
    if net is None:
        raise ValueError("A compact live session requires the original Qwen4 network")
    n = record["anchor"]
    steps = record["steps"]
    if not (
        type(n) is int
        and 0 <= n < record["count"]
        and record["count"] - n <= MAX_STEPS
        and isinstance(steps, list)
        and 1 <= len(steps) <= MAX_TURNS
    ):
        raise ValueError("Invalid live log bounds")
    if n:
        state = _load(root / f"live-{record['slot']}.safetensors", record["sha256"])
        if state["ids"].size != n:
            raise ValueError("Invalid live log anchor")
    else:
        if record["sha256"] is not None:
            raise ValueError("Unexpected live log anchor")
        state = {}
    paged = bool(record["spans"])
    if paged and not n:
        raise ValueError("Missing disk anchor")
    for index, step in enumerate(steps):
        size, prompt = step["length"], step["prompt"]
        if not (
            type(size) is type(prompt) is int
            and 1 <= prompt <= size <= MAX_TURN
            and n + size <= record["count"]
        ):
            raise ValueError("Invalid step length")
        delta = _load(_file(root, index), step["sha256"])
        if delta["ids"].shape != (size,) or delta["ids"].dtype != mx.int32:
            raise ValueError("Unexpected token log")
        update = {name: delta[name] for name in ("pending", "1.2", "1.3")}
        update["ids"] = (
            mx.concatenate([state["ids"], delta["ids"]]) if n else delta["ids"]
        )
        for i in GDN:
            layer = net.model.layers[i].linear_attn
            old = (state[f"{i}.0"], state[f"{i}.1"]) if n else (None, None)
            x = delta[f"x.{i}"]
            if x.shape != (1, size, 2048) or x.dtype != mx.bfloat16:
                raise ValueError("Unexpected recurrent input")
            update[f"{i}.0"], update[f"{i}.1"] = _apply(layer, x, prompt, old)
        for i in LAYERS:
            if paged:
                if (n + size) % 4:
                    for j in range(3):
                        name = f"{i}.{j}"
                        update[name] = delta[name]
            else:
                for j, axis in enumerate((2, 2, 1, -1)):
                    name = f"{i}.{j}"
                    x = delta[name]
                    if x.shape[axis] != size:
                        raise ValueError("Unexpected resident delta")
                    update[name] = (
                        mx.concatenate([state[name], x], axis=axis) if n else x
                    )
                name = f"{i}.pool"
                if name in delta:
                    update[name] = delta[name]
        mx.eval(update)
        state = update
        n += size
    if n != record["count"] or _stamp(state) != record["recovered_sha256"]:
        raise ValueError("Rebuilt live state differs from the committed state")
    return state
