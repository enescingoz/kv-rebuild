"""Bounded expert placement with hits, replacement and failed reads."""

from unittest import TestCase

import numpy as np

from .slots import ExpertSlots


class SlotTest(TestCase):
    def test_router_order_and_capacity(self):
        rng = np.random.default_rng(391)
        for size in (8, 16, 76, 80, 188, 192, 256):
            cache = ExpertSlots(size)
            panel = np.full(size, -1, np.int32)
            reads = []

            def fill(ids, dest, panel=panel, reads=reads):
                self.assertEqual(len(dest), len(set(dest)))
                panel[dest] = ids
                reads.append(len(ids))

            for length in [8, 8, 8, size, 8, 8, size] * 24:
                ids = rng.choice(256, size=length, replace=False).tolist()
                pos = cache.lookup(ids, fill)
                self.assertEqual(panel[pos].tolist(), ids)
                self.assertLessEqual(len(cache.resident), size)
                before = sum(reads)
                self.assertEqual(cache.lookup(ids[::-1], fill), pos[::-1])
                self.assertEqual(sum(reads), before)
            if size == 256:
                self.assertEqual(sum(reads), 256)

    def test_a_failed_fill_invalidates_the_panel(self):
        cache = ExpertSlots(8)
        seen = {}
        cache.lookup(
            [1, 2, 3, 4, 5, 6, 7, 8],
            lambda ids, pos: seen.update(zip(ids, pos, strict=True)),
        )

        def fail(ids, pos):
            raise OSError("incomplete row")

        with self.assertRaises(OSError):
            cache.lookup([1, 3, 5, 6, 9, 10, 11, 12], fail)
        self.assertFalse(cache.resident)
        old = []
        self.assertEqual(cache.lookup([1, 7], lambda ids, _: old.extend(ids)), [0, 1])
        self.assertEqual(old, [1, 7])

    def test_reject_invalid_shapes(self):
        for size in (-1, 0, 3, 257):
            with self.assertRaises(ValueError):
                ExpertSlots(size)
        cache = ExpertSlots(8)
        for ids in ([1, 2, 2], [-1], [256], [], list(range(9))):
            with self.assertRaises(ValueError):
                cache.lookup(ids, self.fail)
        self.assertFalse(cache.resident)
