import unittest
from vector import patch, export, here


class Test(unittest.TestCase):
    def setUp(self):
        self.stem = (here / "run/BP0.input").read_bytes()
        self.data = (here / "direction.f32").read_bytes()

    def test_export(self):
        self.assertEqual(export(), self.data)
        self.assertEqual(
            patch(self.stem, self.data, 1), (here / "run/DP0.input").read_bytes()
        )
        self.assertEqual(
            patch(self.stem, self.data, -1), (here / "run/WP0.input").read_bytes()
        )

    def test_refusals(self):
        for x, y, z in [
            (self.stem, self.data[:-1], 1),
            (self.stem, self.data, 0),
            (self.stem + b"0", self.data, 1),
            (self.stem, b"\xff" * 4 + self.data[4:], 1),
        ]:
            with self.assertRaises(ValueError):
                patch(x, y, z)
