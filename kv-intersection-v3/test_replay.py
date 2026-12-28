"""Synthetic checks of the offline demonstration, including raw bit patterns."""

import struct
import unittest

from replay import swap


def cache(source, mode=None):
    raw = bytearray()
    for layer in range(24):
        width = 1024 if layer in (5, 11, 17, 23) else 512
        for kind in (0, 1):
            raw.extend(struct.pack("<II", layer, width))
            for pos in range(4):
                tag = 0 if pos == 0 else source
                if pos in (1, 2) and (mode == "X" or mode == "I" and layer >= 12):
                    tag = 3 - source
                raw.extend(bytes([tag, kind, layer, pos]) * width)
    return bytes(raw)


class SwapTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = cache(1), cache(2)

    def test_halves_and_inverse(self):
        for family, factor in [("X", 2), ("I", 1)]:
            with self.subTest(family=family):
                x, y, n = swap(self.a, self.b, 4, 1, 3, family)
                self.assertEqual((x, y), (cache(1, family), cache(2, family)))
                self.assertEqual(n, 2 * 56 * 1024 * factor)
                self.assertEqual(swap(x, y, 4, 1, 3, family), (self.a, self.b, n))

    def test_metadata(self):
        for variant in (
            self.b[:-1],
            self.b + b"a",
            b"b" + self.b[1:],
            self.b[:8] + b"b" + self.b[9:],
        ):
            with self.assertRaises(ValueError):
                swap(self.a, variant, 4, 1, 3, "I")

    def test_intervals(self):
        for start, end, mode in (
            (0, 3, "I"),
            (1, 4, "X"),
            (3, 3, "I"),
            (2, 1, "I"),
            (1, 3, "L"),
        ):
            with self.assertRaises(ValueError):
                swap(self.a, self.b, 4, start, end, mode)


if __name__ == "__main__":
    unittest.main()
