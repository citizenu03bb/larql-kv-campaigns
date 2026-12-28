from controller import *
from audit import identify
import unittest


class Checks(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(plan()["cap"], 439)

    def test_mirror(self):
        p, x = reference()
        a = model_axis()
        mid, n, e, z = a
        self.assertTrue(np.allclose((x - mid) @ n / (n @ n), [-0.5] * 8 + [0.5] * 8))
        rng = np.random.default_rng(77)
        for v in [*x, mid + 0.32 * n + rng.normal(size=len(n))]:
            d = offsets(v, a)
            after = v + d["M"]
            np.testing.assert_allclose(after + offsets(after, a)["M"], v, atol=1e-10)
            self.assertAlmostEqual(np.linalg.norm(d["M"]), np.linalg.norm(d["Z"]))
            np.testing.assert_allclose(d["W"], -d["M"])
        for m in "MCEWZ":
            h = modify(p, m)
            for key, u in p.items():
                self.assertEqual(h[key][:4].tobytes(), u[:4].tobytes())
                if key[0] < 12 or key[1] == "K":
                    self.assertEqual(h[key].tobytes(), u.tobytes())

    def test_format(self):
        for q, s, i in [
            ("P", " England.", 0),
            ("T", " England", None),
            ("T", " The United States", 1),
            ("H", " CVG.", 1),
            ("H", " NCL", 0),
            ("N", " 'N'", 0),
            ("N", " Newcastle", None),
            ("R", " River Tyne.", 0),
            ("R", " Ohio River", 1),
            ("R", " River Don", None),
        ]:
            self.assertEqual(identify(q, dict(seq=enc(s), leads=[1] * 20))[0], i, s)
