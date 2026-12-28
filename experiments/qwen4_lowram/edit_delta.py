"""Measure reversible BF16 edits against compressing the replacement suffix."""

import zlib

import numpy as np


def compare_suffix(old, new):
    if old.dtype != np.uint16 or new.dtype != old.dtype or old.shape != new.shape:
        raise ValueError("Expected aligned uint16 views of BF16")
    result = {
        "bytes": old.nbytes,
        "equal_bytes": int(np.count_nonzero(old.view(np.uint8) == new.view(np.uint8))),
    }
    for name, values in [
        ("replacement", new),
        ("xor", old ^ new),
        ("delta", new - old),
    ]:
        # Separate high and low bytes identically for all methods.
        packed = zlib.compress(
            values.byteswap().view(np.uint8).reshape(-1, 2).T.tobytes()
        )
        restored = (
            np.frombuffer(zlib.decompress(packed), dtype=np.uint8)
            .reshape(2, -1)
            .T.copy()
            .view(np.uint16)
            .byteswap()
            .reshape(old.shape)
        )
        if name == "xor":
            restored ^= old
        elif name == "delta":
            restored += old
        if not np.array_equal(restored, new):
            raise ArithmeticError("Suffix reconstruction failed")
        result[name] = len(packed)
    return result
