"""Reconstruct the Qwen4 hybrid cache at a chosen point in one generated reply.

Keep a checkpoint just after question prefill. Record the BF16 input of each
Gated DeltaNet (GDN) layer before its projections. Those inputs cut all
dependencies between layers during restore. Only the short convolution and
state transition within each GDN layer still depend on previous positions.
"""

import io
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
from mlx import nn
from mlx_vlm.models.quantized_verifier import optimized_affine_linear
from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update

from .corpus import LIMIT
from .history import LAYERS, report_path, sha
from .reader import SelectedCache
from .weights import REVISION, empty_cache, lang

GDN = tuple(i for i in range(40) if i not in LAYERS)
TILE = 8


def save_tensors(path, tensors, meta):
    """Publish a private safetensors file only once, after flushing the data."""
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as d:
        tmp = Path(d) / "tape.safetensors"
        mx.save_safetensors(str(tmp), tensors, meta)
        os.chmod(tmp, 0o600)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
            checksum = sha(f.read())
        os.link(tmp, path)
    return checksum


def load_transition(st, i):
    """Skip expert, attention, PLE, embedding, mixer and readout weights."""
    layer = lang.Qwen4ExpGatedDeltaNet(st.c)
    prefix = f"model.layers.{i}.linear_attn."
    core = SimpleNamespace()
    for name in ("in_proj_qkv", "in_proj_a", "in_proj_b", "conv1d"):
        setattr(core, name, st.component(prefix + name, getattr(layer, name)))
    for name in ("A_log", "dt_bias"):
        setattr(core, name, st.tensor("language_model." + prefix + name))
    return core


def checkpoint_id(history):
    if history is None:
        return sha(b"qwen4-rewind-empty-v1")
    return sha(report_path(history.root, history.n).read_bytes())


def _project(linear, x):
    """Preserve single-token reductions when replaying a long run of known rows."""
    parts = []
    for j in range(0, x.shape[1], TILE):
        out = optimized_affine_linear(linear, x[:, j : j + TILE])
        if out is None:
            raise ValueError("Unsupported Qwen4 projection layout")
        parts.append(out)
    return mx.concatenate(parts, axis=1)


def transition(layer, x, window, state, *, project=_project):
    """Replay the state update only. The GDN readout has no effect on this state."""
    n = x.shape[1]
    qkv = project(layer.in_proj_qkv, x)
    a = project(layer.in_proj_a, x)
    b = project(layer.in_proj_b, x)
    window = mx.concatenate([window, qkv], axis=1)
    conv = nn.silu(layer.conv1d(window))
    _, k, v = mx.split(conv, [2048, 4096], axis=-1)
    k = k.reshape(1, n, 16, 128)
    k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True) + 1e-6)
    # The runtime's update also computes a disposable readout. Use k in
    # the unused query slot. The recurrent write uses only k, v and gates.
    _, state = gated_delta_update(
        k, k, v.reshape(1, n, 32, 128), a, b, layer.A_log, layer.dt_bias, state=state
    )
    return mx.contiguous(window[:, -3:]), state


class _Observe:
    """Observe ordinary singleton decode without changing any model arithmetic."""

    def __init__(self, target, rows):
        self.target = target
        self.rows = rows

    def __call__(self, x, **kwargs):
        if x.shape != (1, 1, 2048) or x.dtype != mx.bfloat16:
            raise ValueError("Expected singleton GDN decode after prefill")
        self.rows.append(x)
        return self.target(x, **kwargs)


class Recorder:
    """One append per consumed token. The last prediction is still pending."""

    def __init__(self, cache, suffix_ids, pending):
        self.history = getattr(cache[3], "history", None)
        self.prefix = self.history.n if self.history is not None else 0
        self.anchor = cache[3].offset
        if self.anchor != self.prefix + len(suffix_ids) or not suffix_ids:
            raise ValueError("Expected complete prompt suffix after the saved prefix")
        self.ids = [*suffix_ids, pending]
        self.windows = []
        self.rows = {i: [] for i in GDN}
        self.initial = {
            f"anchor.{i}.{j}": x for i in GDN for j, x in enumerate(cache[i].cache)
        }

    @contextmanager
    def observe(self, net):
        layers = net.model.layers
        original = {i: layers[i].linear_attn for i in GDN}
        try:
            for i in GDN:
                layers[i].linear_attn = _Observe(original[i], self.rows[i])
            yield self
        finally:
            for i, layer in original.items():
                layers[i].linear_attn = layer

    def append(self, cache, pending):
        n = len(self.windows) + 1
        if any(len(rows) != n for rows in self.rows.values()) or any(
            cache[i].offset != self.anchor + n for i in LAYERS
        ):
            raise ValueError("Incomplete or repeated decoder step")
        # Layer 1 additionally has a dilated PLE window. Only one new
        # normalized row per position is necessary. IDs supply its n-gram state.
        self.windows.append(cache[1][2][:, -1:])
        self.ids.append(pending)

    def finish(self, cache):
        n = len(self.windows)
        if any(len(rows) != n for rows in self.rows.values()):
            raise ValueError("Missing GDN rows")
        tensors = dict(self.initial)
        tensors["ids"] = mx.array(self.ids, dtype=mx.int32)
        tensors["ple"] = (
            mx.concatenate(self.windows, axis=1)
            if n
            else mx.zeros((1, 0, 8192), mx.bfloat16)
        )
        for i, rows in self.rows.items():
            tensors[f"x.{i}"] = (
                mx.concatenate(rows, axis=1)
                if n
                else mx.zeros((1, 0, 2048), mx.bfloat16)
            )
        for i in LAYERS:
            c = cache[i]
            if (
                getattr(c, "history", None) is not self.history
                or c.offset != self.anchor + n
            ):
                raise ValueError("Mixed histories or incomplete sparse layer")
            # Resident KV arrays can include uncommitted capacity.
            width = c.offset - self.prefix
            tensors[f"k.{i}"] = c.keys[:, :, :width]
            tensors[f"v.{i}"] = c.values[:, :, :width]
            tensors[f"index.{i}"] = c.index_keys
            if self.history is None:
                tensors[f"positions.{i}"] = c.index_position_ids
            else:
                tensors[f"pool.{i}"] = c.index_block_keys[:, :, c.base // 4 :]
        return Tape(self.history, self.anchor, tensors)


class Tape:
    """Immutable inputs for a range of branching points after a prepared prefix."""

    def __init__(self, history, anchor, tensors):
        self.history, self.anchor, self.tensors = history, anchor, tensors
        if (
            mx.__version__ != "0.32.5"
            or mx.device_info()["architecture"] != "applegpu_g17g"
            or os.environ.get("MLX_SDPA_BLOCKS", "0") not in ("0", "64")
        ):
            raise ValueError("Rewind verified only on M5 and MLX 0.32.5")
        self.prefix = history.n if history is not None else 0
        self.length = tensors["ids"].size - 1 - (anchor - self.prefix)
        n = self.length
        width = anchor - self.prefix + n
        if not self.prefix < anchor <= anchor + n <= LIMIT or self.prefix % 4:
            raise ValueError("Invalid rewind range")
        shapes = {"ids": ((width + 1,), mx.int32), "ple": ((1, n, 8192), mx.bfloat16)}
        for i in GDN:
            shapes[f"anchor.{i}.0"] = ((1, 3, 8192), mx.bfloat16)
            shapes[f"anchor.{i}.1"] = ((1, 32, 128, 128), mx.float32)
            shapes[f"x.{i}"] = ((1, n, 2048), mx.bfloat16)
        shapes["anchor.1.2"] = ((1, 9, 8192), mx.bfloat16)
        shapes["anchor.1.3"] = ((1, 2), mx.int64)
        for i in LAYERS:
            for kind in ("k", "v"):
                shapes[f"{kind}.{i}"] = ((1, 2, width, 256), mx.bfloat16)
            shapes[f"index.{i}"] = ((1, width, 128), mx.bfloat16)
            if self.history is None:
                shapes[f"positions.{i}"] = ((1, width), mx.int32)
            else:
                shapes[f"pool.{i}"] = ((1, 1, width // 4, 128), mx.bfloat16)
        if {k: (x.shape, x.dtype) for k, x in tensors.items()} != shapes:
            raise ValueError("Missing or invalid rewind tensors")
        mx.eval(tensors)
        self.ids = tensors["ids"].tolist()
        if min(self.ids) < 0 or max(self.ids) >= 248320:
            raise ValueError("Invalid token in rewind tape")

    def save(self, path):
        """Persist a private sidecar without overwriting any existing files."""
        path = Path(path)
        meta = {
            "format": "qwen4-rewind-1",
            "revision": REVISION,
            "prefix_checkpoint": checkpoint_id(self.history),
            "anchor": str(self.anchor),
        }
        return save_tensors(path, self.tensors, meta)

    @classmethod
    def load(cls, history, path, checksum):
        data = Path(path).read_bytes()
        if sha(data) != checksum:
            raise ValueError("Rewind tape checksum mismatch")
        tensors, meta = mx.load(
            io.BytesIO(data), format="safetensors", return_metadata=True
        )
        if (
            meta.get("format") != "qwen4-rewind-1"
            or meta.get("revision") != REVISION
            or meta.get("prefix_checkpoint") != checkpoint_id(history)
        ):
            raise ValueError("Rewind tape belongs to another checkpoint or format")
        tape = cls(history, int(meta["anchor"]), tensors)
        tape.checksum = checksum
        return tape

    def _recurrent(self, steps, layer_at, project, *, staged=False, index=None):
        """Recover just the recurrent rows. A staged call releases each layer."""
        if type(steps) is not int or not 0 <= steps <= self.length:
            raise ValueError("Position outside the recorded reply")
        d = self.tensors
        width = self.anchor - self.prefix + steps
        result = [empty_cache(i) for i in range(40)]
        for i in GDN:
            window, state = d[f"anchor.{i}.0"], d[f"anchor.{i}.1"]
            if steps:
                layer = layer_at(i)
                window, state = transition(
                    layer,
                    d[f"x.{i}"][:, :steps],
                    window,
                    state,
                    project=index.projector(self, i, layer) if index else project,
                )
            if staged:
                mx.eval(window, state)
            result[i][0], result[i][1] = window, state
        result[1][2] = mx.concatenate([d["anchor.1.2"], d["ple"][:, :steps]], axis=1)[
            :, -9:
        ]
        result[1][3] = mx.concatenate(
            [d["anchor.1.3"], d["ids"][None, width - steps : width].astype(mx.int64)],
            axis=1,
        )[:, -2:]
        return result, width

    def cut(self, store, steps, *, index=None):
        """Produce a single-point file without opening any experts or KV pages."""
        cc, width = self._recurrent(
            steps,
            lambda i: load_transition(store, i),
            _project,
            staged=True,
            index=index,
        )
        old = self.tensors
        tensors = {f"anchor.{i}.{j}": x for i in GDN for j, x in enumerate(cc[i].cache)}
        tensors["ids"] = old["ids"][: width + 1]
        tensors["ple"] = old["ple"][:, :0]
        for i in GDN:
            tensors[f"x.{i}"] = old[f"x.{i}"][:, :0]
        for i in LAYERS:
            for kind in ("k", "v"):
                tensors[f"{kind}.{i}"] = old[f"{kind}.{i}"][:, :, :width]
            tensors[f"index.{i}"] = old[f"index.{i}"][:, :width]
            if self.history is None:
                tensors[f"positions.{i}"] = old[f"positions.{i}"][:, :width]
            else:
                tensors[f"pool.{i}"] = old[f"pool.{i}"][:, :, : width // 4]
        return Tape(self.history, self.prefix + width, tensors)

    def restore(self, net, steps, *, project=_project, index=None):
        """Return independent cache objects and the unconsumed next input."""
        result, width = self._recurrent(
            steps, lambda i: net.model.layers[i].linear_attn, project, index=index
        )
        d = self.tensors
        for i in LAYERS:
            if self.history is None:
                result[i].state = (
                    d[f"k.{i}"][:, :, :width],
                    d[f"v.{i}"][:, :, :width],
                    d[f"index.{i}"][:, :width],
                    d[f"positions.{i}"][:, :width],
                )
                continue
            c = result[i] = SelectedCache(self.history, i, compact=True)
            c.keys, c.values = (d[f"{kind}.{i}"][:, :, :width] for kind in ("k", "v"))
            c.index_keys = d[f"index.{i}"][:, :width]
            c.index_block_keys = mx.concatenate(
                [c.index_block_keys, d[f"pool.{i}"][:, :, : width // 4]], axis=2
            )
            c.offset = self.prefix + width
        mx.eval([c.state for c in result])
        return result, self.ids[width]
