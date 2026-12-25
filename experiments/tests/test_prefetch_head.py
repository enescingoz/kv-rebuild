"""A full traversal must not expose a partially filled or overwritten KV head."""

import threading
import unittest

from native import LAYERS
from paired_decode import schedule
from prefetch_head import PrefetchHead


class Archive:
    size = 8

    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail
        self.ready = threading.Event()

    def read_head_into(self, layer, h, key, buf):
        index = layer * 2 + h
        self.calls.append((index, key))
        if key == "k" and index == 1:
            self.ready.set()
            if self.fail:
                raise ValueError("Truncated")
        buf[:] = bytes([index + int(key == "v")]) * len(buf)

    def read_pair(self, layer, h, k, v):
        index = 2 * layer + h
        self.calls.append(index)
        if index == 1:
            self.ready.set()
            if self.fail:
                raise ValueError("Truncated")
        k[:] = bytes([index]) * len(k)
        v[:] = bytes([index + 1]) * len(v)


class PrefetchTests(unittest.TestCase):
    def test_each_reader_occupies_each_slot(self):
        order = list(schedule())
        self.assertEqual(len(order), 18)
        self.assertEqual([x[1:] for x in order[:9]], [x[1:] for x in order[9:][::-1]])
        for j in range(3):
            self.assertCountEqual(
                [m for _, _, m in order[j:9:3]], ("direct", "keys", "pair")
            )
            self.assertCountEqual(
                [m for _, q, m in order[:9] if q == j], ("direct", "keys", "pair")
            )

    def test_only_one_future_and_two_distinct_buffers(self):
        data = Archive()
        with PrefetchHead(10) as pair:
            for step in range(2):
                for i in range(2 * LAYERS):
                    pair.load(data, i // 2, i % 2, 8)
                    if step == i == 0:
                        self.assertTrue(data.ready.wait(5))
                        self.assertEqual(data.calls, [0, 1])
                    for j, b in enumerate(pair.live.buffers):
                        self.assertEqual(bytes(b[:2048]), bytes([i + j]) * 2048)
                    self.assertIsNot(pair.live, pair.spare)
        self.assertEqual(data.calls, list(range(2 * LAYERS)) * 2)
        with self.assertRaises(RuntimeError):
            pair.load(data, 0, 0, 8)

    def test_rotating_only_keys_preserves_active_values(self):
        data = Archive()
        with PrefetchHead(10, keys_only=True, layers=2) as pair:
            values = pair.live.buffers[1]
            original = pair.live.buffers[0]
            spare = pair.buf
            for i in range(4):
                pair.load(data, i // 2, i % 2, 8)
                if i == 0:
                    self.assertTrue(data.ready.wait(5))
                    self.assertEqual(data.calls, [0, (1, "k")])
                self.assertIs(pair.live.buffers[0], spare if i % 2 else original)
                self.assertIs(pair.live.buffers[1], values)
                for j, b in enumerate(pair.live.buffers):
                    self.assertEqual(bytes(b[:2048]), bytes([i + j]) * 2048)
        self.assertEqual(
            data.calls, [0, (1, "k"), (1, "v"), (2, "k"), (2, "v"), (3, "k"), (3, "v")]
        )

    def test_failed_key_read_never_requests_values(self):
        data = Archive(fail=True)
        with (
            self.assertRaisesRegex(ValueError, "Truncated"),
            PrefetchHead(10, keys_only=True) as pair,
        ):
            pair.load(data, 0, 0, 8)
            pair.load(data, 0, 1, 8)
        self.assertEqual(data.calls, [0, (1, "k")])

    def test_propagate_failed_read_before_using_buffer(self):
        data = Archive(fail=True)
        with self.assertRaisesRegex(ValueError, "Truncated"), PrefetchHead(10) as pair:
            pair.load(data, 0, 0, 8)
            pair.load(data, 0, 1, 8)
        self.assertEqual(data.calls, [0, 1])

    def test_reject_short_or_reordered_traversal(self):
        data = Archive()
        with (
            self.assertRaisesRegex(RuntimeError, "Incomplete"),
            PrefetchHead(10) as pair,
        ):
            pair.load(data, 0, 0, 8)
        for store, i, h, prefix in [
            (Archive(), 0, 1, 8),
            (data, 0, 1, 7),
            (data, 1, 0, 8),
        ]:
            with (
                self.assertRaisesRegex(ValueError, "Mismatched"),
                PrefetchHead(10) as pair,
            ):
                pair.load(data, 0, 0, 8)
                pair.load(store, i, h, prefix)
