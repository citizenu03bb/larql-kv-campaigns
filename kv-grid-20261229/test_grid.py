import unittest

import controller
from controller import *

V4 = Path("../kv-selectivity-v4/run")


class T(unittest.TestCase):
    def test_push_rebuilds_v5(self):
        for r in range(2):
            assert pack_kv(patch("D", r), 5) == (NATIVE[0] / f"DP{r}.input").read_bytes()

    def test_v4_construction(self):
        """The same two functions rebuild V4's own swap and push inputs."""
        old = controller.native
        controller.native = lambda r: read_kv((V4 / f"BP{r}.input").read_bytes(), 5)
        try:
            for m in "ID":
                for r in range(2):
                    assert pack_kv(patch(m, r), 5) == (V4 / f"{m}P{r}.input").read_bytes()
        finally:
            controller.native = old

    def test_questions_match_v5(self):
        for d in NATIVE:
            old = json.load(open(d.parent / "plan.json"))["qs"]
            for q, (s, f) in Q.items():
                assert old[q] == [s, f]

    def test_only_city_row_changes(self):
        for m, r in design():
            a, b = native(r), patch(m, r)
            for k in a:
                n = 4 if k[0] >= 12 else 5
                assert a[k][:n].tobytes() == b[k][:n].tobytes()

    def test_plan(self):
        self.assertEqual(plan()["cap"], 301)
        self.assertEqual(len(design()), 10)
