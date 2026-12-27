"""Refresh draft rows from the actual current query during dense verification.

Only the root of the proposal tree is a committed token. Its queries are
available before we know which descendants will survive. Never let a
speculative child control the next round's cache. The full verifier uses
the unchanged disk history and does not consult this selection.
"""

from hashlib import sha256

import mlx.core as mx
import numpy as np

BAND = 4096


def salient(keys, query, band=BAND):
    """Pick a real row in each band using the six root scores of one KV head."""
    if (
        keys.ndim != 2
        or keys.shape[1] != 128
        or not 0 < keys.shape[0] <= 131072
        or query.ndim != 3
        or query.shape[1:] != (6, 128)
        or not query.shape[0]
        or not 1 <= band <= 16384
    ):
        raise ValueError("Expected historical rows and a root query")
    # Normalize separately per query so a head with large dot products
    # cannot dominate selection solely because it has a different scale.
    score = (query[0] @ keys.T).astype(mx.float32)
    rank = mx.max(score - mx.max(score, axis=-1, keepdims=True), axis=0)
    remainder = keys.shape[0] % band
    if remainder:
        rank = mx.pad(rank, (0, band - remainder), constant_values=-float("inf"))
    bands = rank.reshape(-1, band)
    return mx.argmax(bands, axis=1).astype(mx.int32) + band * mx.arange(
        bands.shape[0], dtype=mx.int32
    )


def combine_bias(base, weights, live):
    """Use weight one on fresh rows and suppress the old copies of overlaps."""
    if (
        base.ndim != 1
        or not base.size
        or weights.shape != base.shape
        or live.ndim != 1
        or not live.size
        or np.any(live[1:] <= live[:-1])
    ):
        raise ValueError("Expected an ordered set of live positions")
    where = np.minimum(np.searchsorted(base, live), base.size - 1)
    duplicates = where[base[where] == live]
    bias = weights.copy()
    bias[duplicates] = -np.inf
    return np.concatenate((bias, np.zeros(live.size, np.float32))), int(
        live.size - duplicates.size
    )


def used_rows(refresh, rounds):
    """Count selections used by a later draft, with multiplicity per round.

    A final root-only check (e.g. one remaining position) does not call the
    draft model. An early stop can instead leave a one-node tree after a
    forecast. Use the explicit call count when stopping is enabled.
    """
    if not refresh:
        return 0
    if len(refresh) != len(rounds):
        raise ValueError("Missing refresh metadata")
    return sum(
        r["outside_base"]
        for r, following in zip(refresh[:-1], rounds[1:], strict=True)
        if following.get("forecasts", len(following["nodes"]) - 1) > 0
    )


class LiveRows:
    """One immutable prompt sample plus the newest refresh, bounded per layer."""

    def __init__(self, size, band=BAND):
        self.size = size
        self.band = band
        self.base = {}
        self.selected = {}
        self.history = []
        self.digest = None

    def remember(self, layer, head, positions, weights):
        if layer <= 0 or head not in (0, 1) or (layer, head) in self.base:
            raise ValueError("Invalid or duplicate sample")
        pos, bias = np.asarray(positions).copy(), np.asarray(weights).copy()
        if (
            pos.ndim != 1
            or pos.shape != bias.shape
            or not pos.size
            or pos[0] < 0
            or pos[-1] >= self.size
            or np.any(pos[1:] <= pos[:-1])
        ):
            raise ValueError("Expected unique ordered sample rows")
        self.base[layer, head] = pos, bias

    def begin(self):
        if self.selected or self.digest is not None:
            raise RuntimeError("Unfinished KV refresh")
        self.digest = sha256()
        self.count = 0
        self.new = 0
        self.layers = []

    def collect(self, layer, head, start, keys, values, query):
        """Copy live rows before the CPU reuses the segment buffer."""
        if not layer or len(self.base[layer, head][0]) == self.size:
            return
        if self.digest is None or keys.shape != values.shape:
            raise ValueError("Expected an active round and one KV head")
        pos = salient(keys, query, self.band)
        part = (
            mx.take(keys, pos, axis=0),
            mx.take(values, pos, axis=0),
            pos + start,
        )
        mx.eval(part)
        self.selected.setdefault(layer, [[], []])[head].append(part)

    def apply(self, layer, bank):
        """Replace the previous round's extras. Keep every base sample fixed."""
        if layer not in self.selected:
            return
        parts = self.selected.pop(layer)
        if not all(parts) or layer in self.layers:
            raise ValueError("Incomplete or repeated head pair")
        arrays = [
            mx.stack(
                [mx.concatenate([part[j] for part in head], axis=0) for head in parts]
            )[None]
            for j in range(3)
        ]
        mx.eval(arrays)
        positions = np.asarray(arrays[2])[0]
        weights = []
        limit = len(self.base[layer, 0][0])
        for h, pos in enumerate(positions):
            base, bias = self.base[layer, h]
            if len(base) != limit or pos[0] < 0 or pos[-1] >= self.size:
                raise ValueError("Invalid historical position or budget")
            corrected, new = combine_bias(base, bias, pos)
            weights.append(corrected)
            self.count += len(pos)
            self.new += new
        self.layers.append(layer)
        self.digest.update(np.asarray([layer, positions.shape[1]], "<u4").tobytes())
        self.digest.update(positions.astype("<u4", copy=False).tobytes())
        pair = tuple(
            mx.concatenate([old[:, :, :limit], extra], axis=2)
            for old, extra in zip(bank[layer][:2], arrays[:2], strict=True)
        )
        updated = (*pair, mx.array(np.stack(weights))[None])
        mx.eval(updated)
        bank[layer] = updated

    def finish(self):
        expected = sorted(
            l
            for (l, h), (pos, _) in self.base.items()
            if h == 0 and len(pos) < self.size
        )
        if self.selected or self.digest is None or self.layers != expected:
            raise RuntimeError("Incomplete KV refresh")
        self.history.append(
            {
                "layers": len(self.layers),
                "selected": self.count,
                "outside_base": self.new,
                "positions_sha256": self.digest.hexdigest(),
            }
        )
        self.digest = None
