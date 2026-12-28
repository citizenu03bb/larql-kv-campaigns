import unittest
from controller import plan, read, v3, patch
from audit import score, ids


class Test(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(plan()["cap"], 491)
        a, b = [read((v3 / f"G1_{s}.kv").read_bytes(), 8) for s in "AB"]
        for m in "IV":
            d = patch(a, b, m)
            for (l, k), x in d.items():
                self.assertEqual(x[:-1].tobytes(), a[l, k][:-1].tobytes())
                self.assertEqual(
                    x[-1].tobytes(),
                    (b if l >= 12 and m in ("I", k) else a)[l, k][-1].tobytes(),
                )

    def test_positive(self):
        for q, r, s in [
            ("P", 0, " Au."),
            ("T", 1, " Ag."),
            ("U", 2, " Cu."),
            ("N", 0, " 79."),
            ("N", 1, " 47,"),
            ("M", 1, " 107.8"),
            ("M", 0, " 197 "),
        ]:
            self.assertTrue(score(dict(seq=ids(s), leads=[0.25] * 9), q, r))
            self.assertFalse(score(dict(seq=ids(s), leads=[0.249] * 9), q, r))

    def test_negative(self):
        for q, r, s in [
            ("N", 0, " 790"),
            ("M", 0, " 196.1"),
            ("M", 1, " 1078.9"),
            ("N", 0, " 47."),
        ]:
            self.assertFalse(score(dict(seq=ids(s), leads=[1] * 10), q, r))
