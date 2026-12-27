"""Per-layer bounded cache of the original quantized expert rows."""

import numpy as np


class ExpertSlots:
    """Pin every requested ID together. Replacements use only past router choices.

    The caller owns the panel. The map is valid only after all nine parts of
    every new row have been filled. Invalidate the map if a read fails partway.
    """

    def __init__(self, capacity):
        if not 8 <= capacity <= 256:
            raise ValueError("Use 8 to 256 expert slots")
        self.capacity = capacity
        self.resident = {}
        self.rank = np.zeros(256, dtype=np.float32)

    def lookup(self, ids, fill):
        wanted = set(ids)
        if (
            not ids
            or len(wanted) != len(ids)
            or len(ids) > self.capacity
            or min(ids) < 0
            or max(ids) >= 256
        ):
            raise ValueError("Expected unique routed expert IDs within capacity")
        resident = self.resident
        new = [i for i in ids if i not in resident]
        self.rank *= 0.96
        self.rank[ids] += 1
        if new:
            # An unfilled cache has a dense range of occupied slots. Once
            # full, reuse the least frequent unpinned rows in a single batch.
            slots = list(
                range(len(resident), min(len(resident) + len(new), self.capacity))
            )
            extra = len(new) - len(slots)
            if extra:
                evict = sorted(
                    (i for i in resident if i not in wanted), key=self.rank.__getitem__
                )[:extra]
                slots.extend(resident[i] for i in evict)
            try:
                fill(new, slots)
                if extra:
                    for i in evict:
                        del resident[i]
                resident.update(zip(new, slots, strict=True))
            except BaseException:
                resident.clear()
                self.rank.fill(0)
                raise
        return [resident[i] for i in ids]
