from controller import derive, modify, pack
from apply_values import apply
import unittest


class Apply(unittest.TestCase):
    def test_equal(self):
        p, d, z = derive()
        for r in (0, 1):
            for m in "VF":
                self.assertEqual(
                    apply(pack(p, 5), 1 - 2 * r, m == "F"),
                    pack(modify(p, m, r, d, z), 5),
                )

    def test_bad(self):
        p, _, _ = derive()
        b = pack(p, 5)
        for data in [b[:-1], b + b"0", b[1:], b[:8] + b"\xff" * 4 + b[12:]]:
            with self.assertRaises(ValueError):
                apply(data, 1)
