"""Keep the order within every MLX two-pass SDPA reduction lane."""

import numpy as np

from .history import WIDTH


def destinations(blocks, total, *, lanes=64):
    """Map chronological four-token blocks to compact positions in the same lane.

    A masked-out key contributes nothing. In the two-pass vector kernel on
    this M5, position j is accumulated in partial j % 64. A new position
    must have the same residue and the same rank among visible keys in that
    partial. The length threshold for the two-pass kernel is 4096 here.
    """
    if total < 4096 or lanes % WIDTH or lanes <= 0:
        raise ValueError("Unsupported attention layout")
    blocks = np.asarray(blocks, dtype=np.int64)
    if (
        blocks.ndim != 1
        or not blocks.size
        or blocks[0] < 0
        or blocks[-1] * WIDTH >= total
        or np.any(np.diff(blocks) <= 0)
    ):
        raise ValueError("Expected strictly increasing visible block numbers")
    residues = lanes // WIDTH
    cols = blocks % residues
    order = np.argsort(cols, kind="stable")
    starts = np.cumsum(np.bincount(cols, minlength=residues)) - np.bincount(
        cols, minlength=residues
    )
    rows = np.empty_like(blocks)
    rows[order] = np.arange(len(blocks)) - starts[cols[order]]
    indices = rows * residues + cols
    length = max(4096, ((int(indices.max()) + 1) * WIDTH + lanes - 1) // lanes * lanes)
    return indices, length


def compact_mask(blocks, total, *, compact=True):
    if compact:
        dest, length = destinations(blocks, total)
    else:
        dest, length = blocks, total
    visible = (blocks[:, None] * 4 + np.arange(4)) < total
    pos = (dest[:, None] * 4 + np.arange(4))[visible]
    mask = np.zeros(length, dtype=bool)
    mask[pos] = True
    return pos, mask
