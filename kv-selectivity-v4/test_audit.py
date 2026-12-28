import unittest
from audit import classify, ids, rows, old


class Cases(unittest.TestCase):
    def test_matches(self):
        for q, r, s in [
            ("P", 0, " United Kingdom."),
            ("T", 1, " United States of"),
            ("R", 0, " River Thames"),
            ("R", 1, " Chicago River."),
            ("H", 1, " Chicago O'Hare"),
            ("N", 1, " C."),
        ]:
            seq = ids(s)
            self.assertEqual(
                classify(q, dict(seq=seq, leads=[0.25] * len(seq))), (r, True)
            )
            self.assertEqual(
                classify(q, dict(seq=seq, leads=[0.09] * len(seq))), (r, False)
            )

    def test_no_prefix_confusion(self):
        for q, s in [
            ("R", " Chicago"),
            ("N", " London"),
            ("H", " O'H"),
            ("H", " HeathrowX"),
        ]:
            self.assertEqual(
                classify(q, dict(seq=ids(s), leads=[1] * 10)), (None, False)
            )

    def test_size(self):
        with self.assertRaises(AssertionError):
            rows(old / "G1_A.kv", 7)
