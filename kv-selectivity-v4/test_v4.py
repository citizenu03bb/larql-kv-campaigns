import unittest
from controller import parents, pack, mix, target, country, plan, read


class Test(unittest.TestCase):
    def test_archives(self):
        a, b = parents()
        for m in "IKV":
            c = mix(a, b, m)
            for l, k in c:
                src = b if l >= 12 and m in ("I", k) else a
                self.assertEqual(c[l, k][4].tobytes(), src[l, k][4].tobytes())
            self.assertEqual(pack(mix(c, a, m), 8), pack(a, 8))

    def test_caps(self):
        self.assertEqual(plan()["cap"], 521)

    def test_invalid(self):
        with self.assertRaises(Exception):
            read(b"", 5)

    def test_gate(self):
        self.assertTrue(target(country[0], [0.1, 0.25], 0))
        self.assertFalse(target(country[0], [0.1, 0.249], 0))
        self.assertFalse(target(country[1], [1, 1], 0))
