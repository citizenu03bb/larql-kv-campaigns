import unittest
from controller import derive, modify, pack, plan, enc
from audit import identify
import numpy as np


class Checks(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(plan()["cap"], 469)

    def test_arms(self):
        p, d, z = derive()
        self.assertEqual(pack(p, 5), pack(modify(p, "zero", 0, d, z), 5))
        for m in "VDKWZF":
            a = modify(p, m, 0, d, z)
            for key, x in a.items():
                self.assertEqual(x[:4].tobytes(), p[key][:4].tobytes())
                self.assertEqual(
                    x[4].tobytes() != p[key][4].tobytes(),
                    key[0] >= 12 and (m == "D" or key[1] == ("K" if m == "K" else "V")),
                )
                if m == "F":
                    np.testing.assert_allclose(
                        np.linalg.norm(x[4].reshape(2, -1), axis=1),
                        np.linalg.norm(p[key][4].reshape(2, -1), axis=1),
                        rtol=1e-6,
                    )

    def test_format(self):
        for q, s, i in [
            ("P", " Scotland.", 0),
            ("T", " Scotland", None),
            ("T", " the United States.", 1),
            ("T", " United Kingdom", 0),
            ("P", " USA", 1),
            ("H", " PHL.", 1),
            ("N", " 'G'", 0),
            ("N", " Glasgow", None),
            ("R", " River Clyde.", 0),
            ("R", " Schuylkill River", 1),
            ("R", " River Don", None),
            ("H", " GLAZ", None),
        ]:
            self.assertEqual(identify(q, dict(seq=enc(s), leads=[1] * 20))[0], i, s)

    def test_confidence(self):
        self.assertEqual(
            identify("P", dict(seq=enc(" United States."), leads=[0.8, 0.18, 0.1])),
            (1, 0.18),
        )
