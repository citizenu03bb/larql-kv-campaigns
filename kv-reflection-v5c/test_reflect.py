import unittest
from controller import pack, reference, modify
from reflect import reflect


class Offline(unittest.TestCase):
    def test_archived(self):
        p, _ = reference()
        b = pack(p, 5)
        for m in "MCEWZ":
            out, x, y = reflect(b, m)
            self.assertEqual(out, pack(modify(p, m), 5))
            if m == "M":
                self.assertAlmostEqual(x, -y, places=6)

    def test_invalid(self):
        p, _ = reference()
        b = pack(p, 5)
        for x in [b[1:], b[:-1], b + b"0", b[:8] + b"\xff" * 4 + b[12:]]:
            with self.assertRaises(ValueError):
                reflect(x)
