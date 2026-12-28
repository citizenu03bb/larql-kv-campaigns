from controller import derive, directions, archive, pack, modify, read, plan, enc
from audit import identify
import unittest
import numpy as np


class Checks(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(plan()["cap"], 451)
        self.assertEqual(len(set(plan()["cities"] + plan()["extra"])), 14)

    def test_arms(self):
        p, d, _ = derive()
        examples = [
            read((archive / f"run/donor{i}_0.kv").read_bytes(), 5) for i in range(4)
        ]
        vec = directions(d, examples[:2] * 3 + examples[2:] * 3)
        self.assertEqual(pack(p, 5), pack(modify(p, "zero", 0, vec), 5))
        for m in "VEAWZ":
            a = modify(p, m, 0, vec)
            for key, x in a.items():
                self.assertEqual(x[:4].tobytes(), p[key][:4].tobytes())
                self.assertEqual(
                    x[4].tobytes() != p[key][4].tobytes(),
                    key[0] >= 12 and key[1] == "V",
                )
            norm = lambda name: np.linalg.norm(np.concatenate(list(vec[name].values())))
            if m in "AZ":
                self.assertAlmostEqual(norm(m) / norm("V"), 1, places=5)
            for k in vec["V"]:
                np.testing.assert_array_equal(vec["E"][k], -vec["W"][k])
                np.testing.assert_allclose(
                    vec["E"][k], vec["V"][k], rtol=1e-4, atol=1e-5
                )

    def test_format(self):
        for q, s, i in [
            ("P", " England.", 0),
            ("T", " England", None),
            ("T", " the United States", 1),
            ("T", " United Kingdom", 0),
            ("H", " MSP.", 1),
            ("H", " LPL", 0),
            ("N", " 'L'", 0),
            ("N", " Liverpool", None),
            ("R", " River Mersey.", 0),
            ("R", " Mississippi River", 1),
            ("R", " River Don", None),
        ]:
            self.assertEqual(identify(q, dict(seq=enc(s), leads=[1] * 20))[0], i, s)
