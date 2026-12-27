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


def paired_mask(numbers, end):
    """Compact two selections jointly and give each query its own causal mask.

    The order within a lane must stay chronological for *both* queries.
    Either query can select a block the other omits. Both still need all
    tokens in their own partial block, including when row two finishes it.
    """
    ids = np.asarray(numbers)
    if (
        ids.shape != (2, 512)
        or ids.dtype.kind not in "iu"
        or not 4098 <= end <= 1048576
        or ids.min() < 0
        or ids[0].max() >= (end - 1) // 4
        or ids[1].max() >= end // 4
    ):
        raise ValueError("Expected two causal selections of 512 blocks")
    a, b = ids.astype(np.int64, copy=False)
    if (end - 1) % 4:
        a = np.append(a, (end - 1) // 4)
    if end % 4:
        b = np.append(b, end // 4)
    blocks, inverse = np.unique(np.concatenate([a, b]), return_inverse=True)
    flags = np.zeros((2, len(blocks)), dtype=bool)
    flags[0, inverse[: len(a)]] = True
    flags[1, inverse[len(a) :]] = True
    if flags[0].sum() != len(a) or flags[1].sum() != len(b):
        raise ValueError("Duplicate QSA blocks in one row")
    pos, panel = compact_mask(blocks, end)
    mask = np.zeros((2, len(panel)), dtype=bool)
    mask[:, pos] = np.repeat(flags, 4, axis=1)[:, : len(pos)]
    # The final position is always in the union, either from the first
    # row's three-token tail or the second row's partial block.
    mask[0, pos[-1]] = False
    return blocks, pos, mask
