import unittest

from reader_capacity import HEAD_ROW, RepeatedHeads


class ToyArchive:
    size = 2
    packed_bytes = 51
    bytes_read = 0
    packed_read = 0

    def read_pair(self, layer, head, k, v):
        self.bytes_read += len(k) + len(v)
        self.packed_read += 6
        k[:] = b"k" * len(k)
        v[:] = b"v" * len(v)


class CapacityTests(unittest.TestCase):
    def test_read_once_per_copy_and_fill(self):
        src = RepeatedHeads(ToyArchive(), 8)
        k, v = bytearray(8 * HEAD_ROW), bytearray(8 * HEAD_ROW)
        src.read_pair(0, 0, k, v)
        self.assertEqual(k, b"k" * len(k))
        self.assertEqual(v, b"v" * len(v))
        self.assertEqual(src.bytes_read, 16 * HEAD_ROW)
        self.assertEqual(src.packed_read, 24)
        self.assertEqual(src.per_scan, 204)
        with self.assertRaises(ValueError):
            src.read_pair(1, 0, k, v)
        src.read_pair(0, 1, k, v)
        self.assertEqual(src.pairs, 2)

    def test_no_partial_or_readonly_copies(self):
        for n in [2, 3, 7]:
            with self.assertRaises(ValueError):
                RepeatedHeads(ToyArchive(), n)
        src = RepeatedHeads(ToyArchive(), 4)
        buf = bytearray(4 * HEAD_ROW)
        for k in (bytes(buf), buf[:-1]):
            with self.assertRaises(ValueError):
                src.read_pair(0, 0, k, buf)
        self.assertEqual(src.pairs, 0)
